use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use nalgebra::{Matrix3, Point3, Rotation3, Vector3};
use rp_domain::{DeterministicRng, FrameId, GrayImageBuf, PinholeRadTan, Point3d, Pose3};
use rp_vision::render_projected_tag36h11;

use crate::euroc::DatasetError;

pub(crate) type KalibrStereo = (PinholeRadTan, Pose3, Option<(PinholeRadTan, Pose3)>, f64);

pub fn generate_synthetic_euroc(
    out_dir: &Path,
    frame_count: usize,
    seed: u64,
    include_apriltag: bool,
) -> Result<(), DatasetError> {
    let cam0_data = out_dir.join("cam0").join("data");
    let gt_dir = out_dir.join("state_groundtruth_estimate0");
    let lidar_dir = out_dir.join("lidar0");
    fs::create_dir_all(&cam0_data)?;
    fs::create_dir_all(&gt_dir)?;
    fs::create_dir_all(&lidar_dir)?;

    let intrinsics = PinholeRadTan::euroc_cam0_default();
    write_sensor_yaml(&out_dir.join("cam0").join("sensor.yaml"), intrinsics)?;

    let mut rng = DeterministicRng::from_seed(seed, FrameId::new(0));
    let mut world_landmarks = Vec::with_capacity(600);
    for _ in 0..600 {
        let x = (rng.next_f64_unit() - 0.5) * 10.0;
        let y = (rng.next_f64_unit() - 0.5) * 6.0;
        let z = 2.0 + rng.next_f64_unit() * 9.0;
        let intensity = 160 + (rng.next_u64() % 95) as u8;
        world_landmarks.push((Point3::new(x, y, z), intensity));
    }

    let mut cam_csv = BufWriter::new(File::create(out_dir.join("cam0").join("data.csv"))?);
    writeln!(cam_csv, "#timestamp [ns],filename")?;

    let mut gt_csv = BufWriter::new(File::create(gt_dir.join("data.csv"))?);
    writeln!(
        gt_csv,
        "#timestamp, p_RS_R_x [m], p_RS_R_y [m], p_RS_R_z [m], q_RS_w [], q_RS_x [], q_RS_y [], q_RS_z []"
    )?;

    let w = intrinsics.width();
    let h = intrinsics.height();
    let mut img_buf = vec![0_u8; w * h];
    let mut tag_canvas = GrayImageBuf::new(w, h)?;
    let mut frame_cloud = Vec::with_capacity(600);

    let tag_world_pose = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(0.45, -0.05, 1.85),
    )?;

    let base_ts = 1_403_636_579_763_555_584_u64;
    let dt_ns = 50_000_000_u64;

    for idx in 0..frame_count {
        let ts = base_ts + (idx as u64) * dt_ns;
        let t_sec = (idx as f64) * 0.05;

        let tx = 0.25 * t_sec + 0.15 * (0.4 * t_sec).sin();
        let ty = 0.08 * (0.6 * t_sec).cos() - 0.08;
        let tz = 0.05 * (0.3 * t_sec).sin();
        let roll = 0.02 * (0.5 * t_sec).sin();
        let pitch = 0.03 * (0.4 * t_sec).cos() - 0.03;
        let yaw = 0.08 * t_sec;

        let rot = Rotation3::from_euler_angles(roll, pitch, yaw);
        let world_from_cam =
            Pose3::from_rotation_matrix_and_translation(*rot.matrix(), Vector3::new(tx, ty, tz))?;
        let cam_from_world = world_from_cam.inverse();

        for y in 0..h {
            let row = y * w;
            let grad = ((y * 40) / h) as u8;
            for x in 0..w {
                img_buf[row + x] = 28_u8.saturating_add(grad);
            }
        }

        frame_cloud.clear();
        for &(pt_world, brightness) in &world_landmarks {
            let pt_cam = cam_from_world.transform_point(pt_world);
            if pt_cam.z > 0.5 && pt_cam.z < 14.0 {
                frame_cloud.push(Point3d::new(pt_cam.x, pt_cam.y, pt_cam.z));
                if let Some((ud, vd)) = intrinsics.project_distorted(pt_cam) {
                    let cx = ud.round() as isize;
                    let cy = vd.round() as isize;
                    draw_high_contrast_patch(&mut img_buf, w, h, cx, cy, brightness);
                }
            }
        }

        if include_apriltag {
            let tag_in_cam = cam_from_world.compose(&tag_world_pose);
            tag_canvas.as_mut_slice().copy_from_slice(&img_buf);
            let _ = render_projected_tag36h11(1, tag_in_cam, 0.30, intrinsics, &mut tag_canvas);
            img_buf.copy_from_slice(tag_canvas.as_slice());
        }

        let filename = format!("{ts}.png");
        write_gray_png(&cam0_data.join(&filename), w, h, &img_buf)?;
        writeln!(cam_csv, "{ts},{filename}")?;

        write_point_cloud_bin(&lidar_dir.join(format!("{ts}.bin")), &frame_cloud)?;

        let p = world_from_cam.translation();
        let q = world_from_cam.quaternion_wxyz();
        writeln!(
            gt_csv,
            "{ts},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9}",
            p.x, p.y, p.z, q[0], q[1], q[2], q[3]
        )?;
    }

    cam_csv.flush()?;
    gt_csv.flush()?;
    Ok(())
}

fn draw_high_contrast_patch(
    img: &mut [u8],
    w: usize,
    h: usize,
    cx: isize,
    cy: isize,
    brightness: u8,
) {
    if cx < 4 || cy < 4 || cx >= (w as isize - 4) || cy >= (h as isize - 4) {
        return;
    }
    for dy in -3_isize..=3 {
        let row = ((cy + dy) as usize) * w;
        for dx in -3_isize..=3 {
            let val = if (dx >= 0) ^ (dy >= 0) {
                brightness
            } else {
                12_u8
            };
            img[row + ((cx + dx) as usize)] = val;
        }
    }
}

fn write_sensor_yaml(path: &Path, intr: PinholeRadTan) -> Result<(), DatasetError> {
    let d = intr.distortion();
    let content = format!(
        "sensor_type: camera\nresolution: [{}, {}]\ncamera_model: pinhole\nintrinsics: [{:.6}, {:.6}, {:.6}, {:.6}]\ndistortion_model: radial-tangential\ndistortion_coefficients: [{:.10}, {:.10}, {:.10}, {:.10}]\n",
        intr.width(),
        intr.height(),
        intr.fx(),
        intr.fy(),
        intr.cx(),
        intr.cy(),
        d[0],
        d[1],
        d[2],
        d[3]
    );
    fs::write(path, content)?;
    Ok(())
}

pub(crate) fn parse_sensor_yaml_str(text: &str) -> Result<(PinholeRadTan, Pose3), DatasetError> {
    let mut resolution = [752_usize, 480_usize];
    let mut intrinsics = [458.654, 457.296, 367.215, 248.375];
    let mut distortion = [-0.283_408_11, 0.073_959_07, 0.000_193_59, 1.761_871_14e-5];
    let mut t_bs = Pose3::identity();

    let mut collecting_tbs = false;
    let mut tbs_buf = String::new();

    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if collecting_tbs {
            tbs_buf.push(' ');
            tbs_buf.push_str(line);
            if line.contains(']') {
                collecting_tbs = false;
                if let Some(p) = parse_tbs_pose(&tbs_buf) {
                    t_bs = p;
                }
            }
            continue;
        }

        if let Some(rest) = line.strip_prefix("data:") {
            tbs_buf.clear();
            tbs_buf.push_str(rest);
            if rest.contains(']') {
                if let Some(p) = parse_tbs_pose(&tbs_buf) {
                    t_bs = p;
                }
            } else {
                collecting_tbs = true;
            }
        } else if let Some(rest) = line.strip_prefix("resolution:") {
            let vals = parse_bracket_f64s(rest);
            if vals.len() >= 2 {
                resolution = [vals[0] as usize, vals[1] as usize];
            }
        } else if let Some(rest) = line.strip_prefix("intrinsics:") {
            let vals = parse_bracket_f64s(rest);
            if vals.len() >= 4 {
                intrinsics = [vals[0], vals[1], vals[2], vals[3]];
            }
        } else if let Some(rest) = line.strip_prefix("distortion_coefficients:") {
            let vals = parse_bracket_f64s(rest);
            if vals.len() >= 4 {
                distortion = [vals[0], vals[1], vals[2], vals[3]];
            }
        }
    }

    let model = PinholeRadTan::new(
        resolution[0],
        resolution[1],
        intrinsics[0],
        intrinsics[1],
        intrinsics[2],
        intrinsics[3],
        distortion[0],
        distortion[1],
        distortion[2],
        distortion[3],
        0.0,
    )?;
    Ok((model, t_bs))
}

pub(crate) fn parse_sensor_yaml(path: &Path) -> Result<(PinholeRadTan, Pose3), DatasetError> {
    let text = fs::read_to_string(path)?;
    parse_sensor_yaml_str(&text)
}

pub(crate) fn parse_kalibr_camchain_yaml(path: &Path) -> Result<KalibrStereo, DatasetError> {
    let text = fs::read_to_string(path)?;
    parse_kalibr_camchain_str(&text)
}

pub(crate) fn parse_kalibr_camchain_str(text: &str) -> Result<KalibrStereo, DatasetError> {
    #[derive(Default)]
    struct CamBlock {
        present: bool,
        res: [usize; 2],
        intr: [f64; 4],
        dist: [f64; 4],
        equidistant: bool,
        t_cam_imu_vals: Vec<f64>,
        timeshift_cam_imu: f64,
    }

    let mut cams = [CamBlock::default(), CamBlock::default()];
    let mut cur: Option<usize> = None;
    let mut collecting_t_cam_imu = false;
    let mut collecting_dist = false;
    let mut dist_buf = String::new();

    for raw_line in text.lines() {
        let trimmed = raw_line.split('#').next().unwrap_or("").trim();
        if trimmed.is_empty() {
            continue;
        }
        if !raw_line.starts_with(' ') && !raw_line.starts_with('\t') {
            collecting_t_cam_imu = false;
            collecting_dist = false;
            if trimmed == "cam0:" {
                cur = Some(0);
                cams[0].present = true;
            } else if trimmed == "cam1:" {
                cur = Some(1);
                cams[1].present = true;
            } else {
                cur = None;
            }
            continue;
        }
        let Some(idx) = cur else {
            continue;
        };
        if collecting_dist {
            dist_buf.push(' ');
            dist_buf.push_str(trimmed);
            if trimmed.contains(']') {
                collecting_dist = false;
                let vals = parse_bracket_f64s(&dist_buf);
                if vals.len() >= 4 {
                    cams[idx].dist = [vals[0], vals[1], vals[2], vals[3]];
                }
            }
            continue;
        }
        if collecting_t_cam_imu {
            if let Some(row) = trimmed.strip_prefix("- ") {
                let vals = parse_bracket_f64s(row);
                cams[idx].t_cam_imu_vals.extend(vals);
                if cams[idx].t_cam_imu_vals.len() >= 16 {
                    collecting_t_cam_imu = false;
                }
                continue;
            }
            collecting_t_cam_imu = false;
        }

        if trimmed == "T_cam_imu:" {
            cams[idx].t_cam_imu_vals.clear();
            collecting_t_cam_imu = true;
        } else if let Some(rest) = trimmed.strip_prefix("resolution:") {
            let vals = parse_bracket_f64s(rest);
            if vals.len() >= 2 {
                cams[idx].res = [vals[0] as usize, vals[1] as usize];
            }
        } else if let Some(rest) = trimmed.strip_prefix("intrinsics:") {
            let vals = parse_bracket_f64s(rest);
            if vals.len() >= 4 {
                cams[idx].intr = [vals[0], vals[1], vals[2], vals[3]];
            }
        } else if let Some(rest) = trimmed.strip_prefix("distortion_model:") {
            cams[idx].equidistant = rest.trim().eq_ignore_ascii_case("equidistant");
        } else if let Some(rest) = trimmed.strip_prefix("timeshift_cam_imu:") {
            if let Ok(ts) = rest.trim().parse::<f64>()
                && ts.is_finite()
                && ts.abs() <= 0.1
            {
                cams[idx].timeshift_cam_imu = ts;
            }
        } else if let Some(rest) = trimmed.strip_prefix("distortion_coeffs:") {
            dist_buf.clear();
            dist_buf.push_str(rest);
            if rest.contains(']') {
                let vals = parse_bracket_f64s(&dist_buf);
                if vals.len() >= 4 {
                    cams[idx].dist = [vals[0], vals[1], vals[2], vals[3]];
                }
            } else {
                collecting_dist = true;
            }
        }
    }

    let build_cam = |b: &CamBlock| -> Result<(PinholeRadTan, Pose3), DatasetError> {
        let model = if b.equidistant {
            PinholeRadTan::new_equidistant(
                b.res[0], b.res[1], b.intr[0], b.intr[1], b.intr[2], b.intr[3], b.dist[0],
                b.dist[1], b.dist[2], b.dist[3],
            )?
        } else {
            PinholeRadTan::new(
                b.res[0], b.res[1], b.intr[0], b.intr[1], b.intr[2], b.intr[3], b.dist[0],
                b.dist[1], b.dist[2], b.dist[3], 0.0,
            )?
        };
        let t_body_from_cam = if b.t_cam_imu_vals.len() >= 16 {
            let v = &b.t_cam_imu_vals;
            let r = Matrix3::new(v[0], v[1], v[2], v[4], v[5], v[6], v[8], v[9], v[10]);
            let t = Vector3::new(v[3], v[7], v[11]);
            Pose3::from_rotation_matrix_and_translation(r, t)?.inverse()
        } else {
            Pose3::identity()
        };
        Ok((model, t_body_from_cam))
    };

    if !cams[0].present {
        return Err(DatasetError::InvalidFormat(
            "camchain.yaml missing cam0 section".to_string(),
        ));
    }
    let (c0, t0) = build_cam(&cams[0])?;
    let c1_opt = if cams[1].present {
        Some(build_cam(&cams[1])?)
    } else {
        None
    };
    Ok((c0, t0, c1_opt, cams[0].timeshift_cam_imu))
}

fn parse_tbs_pose(buf: &str) -> Option<Pose3> {
    let vals = parse_bracket_f64s(buf);
    if vals.len() != 16 {
        return None;
    }
    let r = Matrix3::new(
        vals[0], vals[1], vals[2], vals[4], vals[5], vals[6], vals[8], vals[9], vals[10],
    );
    let t = Vector3::new(vals[3], vals[7], vals[11]);
    Pose3::from_rotation_matrix_and_translation(r, t).ok()
}

fn parse_bracket_f64s(s: &str) -> Vec<f64> {
    let start = s.find('[').map_or(0, |i| i + 1);
    let end = s.rfind(']').unwrap_or(s.len());
    s[start..end]
        .split(',')
        .filter_map(|tok| tok.trim().parse::<f64>().ok())
        .collect()
}

fn write_gray_png(
    path: &Path,
    width: usize,
    height: usize,
    pixels: &[u8],
) -> Result<(), DatasetError> {
    let file = File::create(path)?;
    let w = BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, width as u32, height as u32);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|e| DatasetError::Png(e.to_string()))?;
    writer
        .write_image_data(pixels)
        .map_err(|e| DatasetError::Png(e.to_string()))?;
    Ok(())
}

fn write_point_cloud_bin(path: &Path, points: &[Point3d]) -> Result<(), DatasetError> {
    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(&(points.len() as u32).to_le_bytes())?;
    for pt in points {
        w.write_all(&pt.x.to_le_bytes())?;
        w.write_all(&pt.y.to_le_bytes())?;
        w.write_all(&pt.z.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensor_yaml_parser_handles_multiline_tbs_and_comments() {
        let yaml = r"
# EuRoC camera yaml
sensor_type: camera
T_BS:
  cols: 4
  rows: 4
  data: [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975,
         0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768,
         -0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949,
         0.0, 0.0, 0.0, 1.0] # inline comment
resolution: [752, 480]
intrinsics: [458.654, 457.296, 367.215, 248.375]
distortion_coefficients: [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05]
";
        let res = parse_sensor_yaml_str(yaml);
        assert!(res.is_ok());
        if let Ok((intr, t_bs)) = res {
            assert_eq!(intr.width(), 752);
            assert!((intr.fx() - 458.654).abs() < 1e-6);
            let t = t_bs.translation();
            assert!((t.x - (-0.021_640_145_497_5)).abs() < 1e-6);
            assert!((t.y - (-0.064_676_986_768)).abs() < 1e-6);
        }
    }

    #[test]
    fn kalibr_camchain_yaml_parser_handles_tumvi_equidistant_fisheye() {
        let yaml = r"
cam0:
  T_cam_imu:
  - [-0.9995250378696743, 0.029615343885863205, -0.008522328211654736, 0.04727988224914392]
  - [0.0075019185074052044, -0.03439736061393144, -0.9993800792498829, -0.047443232143367084]
  - [-0.02989013031643309, -0.998969345370175, 0.03415885127385616, -0.0681999605066297]
  - [0.0, 0.0, 0.0, 1.0]
  distortion_coeffs: [0.0034823894022493434, 0.0007150348452162257, -0.0020532361418706202,
    0.00020293673591811182]
  distortion_model: equidistant
  intrinsics: [190.97847715128717, 190.9733070521226, 254.93170605935475, 256.8974428996504]
  resolution: [512, 512]
cam1:
  T_cam_imu:
  - [-0.9995110484978581, 0.030299116376600627, -0.0077218830287333565, -0.053697434688869734]
  - [0.008104079263822521, 0.012511643720192351, -0.9998888851620987, -0.046131737923635924]
  - [-0.030199136245891378, -0.9994625667418545, -0.012751072573940885, -0.07149261284195751]
  - [0.0, 0.0, 0.0, 1.0]
  distortion_coeffs: [0.0034003170790442797, 0.001766278153469831, -0.00266312569781606,
    0.0003299517423931039]
  distortion_model: equidistant
  intrinsics: [190.44236969414825, 190.4344384721956, 252.59949716835982, 254.91723064636983]
  resolution: [512, 512]
";
        let parsed = parse_kalibr_camchain_str(yaml);
        assert!(parsed.is_ok());
        if let Ok((c0, t_b_c0, Some((c1, t_b_c1)), shift)) = parsed {
            assert_eq!(c0.width(), 512);
            assert!(c0.is_equidistant());
            assert!(c1.is_equidistant());
            assert!(shift.abs() < 1e-12);
            let baseline = t_b_c0.inverse().compose(&t_b_c1).translation().norm();
            assert!((baseline - 0.1011).abs() < 0.002, "baseline={baseline}");
        }
    }
}
