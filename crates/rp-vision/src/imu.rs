use nalgebra::{Matrix3, Vector3};
use rp_domain::{ImuSample, Pose3, TimestampNs, so3_exp, so3_log};

#[derive(Debug, Clone, Copy)]
pub struct ImuPreintegrationResult {
    pub delta_rot_body: Matrix3<f64>,
    pub delta_rot_rect0: Matrix3<f64>,
    pub mean_accel_body: Vector3<f64>,
    pub has_accel: bool,
    pub dt_sec: f64,
    pub sample_count: usize,
    pub valid: bool,
}

#[derive(Debug, Clone)]
pub struct ImuPreintegrator {
    gyro_bias: Vector3<f64>,
    bias_initialized: bool,
    gravity_dir_rect0_world: Option<Vector3<f64>>,
    gravity_mag_m_s2: f64,
    static_gyro_sum: Vector3<f64>,
    static_accel_sum: Vector3<f64>,
    static_count: u64,
    prev_gyro: Option<Vector3<f64>>,
    prev_accel: Option<Vector3<f64>>,
    r_body_from_rect0: Matrix3<f64>,
    r_rect0_from_body: Matrix3<f64>,
}

impl ImuPreintegrator {
    #[must_use]
    pub fn new(t_body_from_rect0: Pose3) -> Self {
        let r_bc = t_body_from_rect0.rotation_matrix();
        Self {
            gyro_bias: Vector3::zeros(),
            bias_initialized: false,
            gravity_dir_rect0_world: None,
            gravity_mag_m_s2: 9.81,
            static_gyro_sum: Vector3::zeros(),
            static_accel_sum: Vector3::zeros(),
            static_count: 0,
            prev_gyro: None,
            prev_accel: None,
            r_body_from_rect0: r_bc,
            r_rect0_from_body: r_bc.transpose(),
        }
    }

    pub fn reset(&mut self) {
        self.gyro_bias = Vector3::zeros();
        self.bias_initialized = false;
        self.gravity_dir_rect0_world = None;
        self.gravity_mag_m_s2 = 9.81;
        self.static_gyro_sum = Vector3::zeros();
        self.static_accel_sum = Vector3::zeros();
        self.static_count = 0;
        self.prev_gyro = None;
        self.prev_accel = None;
    }

    #[must_use]
    pub fn gyro_bias(&self) -> Vector3<f64> {
        self.gyro_bias
    }

    #[must_use]
    pub const fn is_bias_initialized(&self) -> bool {
        self.bias_initialized
    }

    pub fn set_bias_from_vi(&mut self, bg: Vector3<f64>) {
        if bg.iter().all(|v| v.is_finite()) && bg.norm() < 0.25 {
            self.gyro_bias = bg;
            self.bias_initialized = true;
        }
    }

    pub fn observe_stationary_samples(&mut self, samples: &[ImuSample]) {
        for s in samples {
            let g = Vector3::new(s.gyro_rad_s[0], s.gyro_rad_s[1], s.gyro_rad_s[2]);
            let a = Vector3::new(s.accel_m_s2[0], s.accel_m_s2[1], s.accel_m_s2[2]);
            if let (Some(pg), Some(pa)) = (self.prev_gyro, self.prev_accel) {
                let dg = (g - pg).norm();
                let da = (a - pa).norm();
                let g_mag = g.norm();
                if dg < 0.025 && da < 0.25 && g_mag < 0.15 {
                    self.static_gyro_sum += g;
                    self.static_accel_sum += a;
                    self.static_count = self.static_count.saturating_add(1);
                    if self.static_count >= 5 {
                        let inv = 1.0 / (self.static_count as f64);
                        self.gyro_bias = self.static_gyro_sum * inv;
                        self.bias_initialized = true;
                        if self.gravity_dir_rect0_world.is_none() {
                            let mean_a = self.static_accel_sum * inv;
                            let mag = mean_a.norm();
                            if mag > 8.5 && mag < 11.2 {
                                self.gravity_mag_m_s2 = mag;
                                let up_body0 = mean_a / mag;
                                self.gravity_dir_rect0_world =
                                    Some(self.r_rect0_from_body * up_body0);
                            }
                        }
                    }
                }
            }
            self.prev_gyro = Some(g);
            self.prev_accel = Some(a);
        }
    }

    pub fn preintegrate_interval(
        &mut self,
        t_prev: TimestampNs,
        t_curr: TimestampNs,
        samples: &[ImuSample],
    ) -> ImuPreintegrationResult {
        self.observe_stationary_samples(samples);

        if samples.len() < 2 || t_curr.raw() <= t_prev.raw() {
            return ImuPreintegrationResult {
                delta_rot_body: Matrix3::identity(),
                delta_rot_rect0: Matrix3::identity(),
                mean_accel_body: Vector3::zeros(),
                has_accel: false,
                dt_sec: 0.0,
                sample_count: samples.len(),
                valid: false,
            };
        }

        let mut delta_r = Matrix3::<f64>::identity();
        let mut total_dt = 0.0_f64;
        let mut accel_sum = Vector3::<f64>::zeros();
        let mut accel_count = 0_usize;

        for pair in samples.windows(2) {
            let s0 = pair[0];
            let s1 = pair[1];
            let t0 = s0.timestamp.raw().max(t_prev.raw());
            let t1 = s1.timestamp.raw().min(t_curr.raw());
            if t1 <= t0 {
                continue;
            }
            let dt = ((t1 - t0) as f64) * 1e-9;
            if dt <= 0.0 || dt > 0.1 {
                continue;
            }
            let w0 = Vector3::new(s0.gyro_rad_s[0], s0.gyro_rad_s[1], s0.gyro_rad_s[2]);
            let w1 = Vector3::new(s1.gyro_rad_s[0], s1.gyro_rad_s[1], s1.gyro_rad_s[2]);
            let w_mid = 0.5 * (w0 + w1) - self.gyro_bias;
            delta_r *= so3_exp(w_mid * dt);
            total_dt += dt;

            let a0 = Vector3::new(s0.accel_m_s2[0], s0.accel_m_s2[1], s0.accel_m_s2[2]);
            let a1 = Vector3::new(s1.accel_m_s2[0], s1.accel_m_s2[1], s1.accel_m_s2[2]);
            accel_sum += 0.5 * (a0 + a1);
            accel_count += 1;
        }

        if total_dt < 1e-4 {
            return ImuPreintegrationResult {
                delta_rot_body: Matrix3::identity(),
                delta_rot_rect0: Matrix3::identity(),
                mean_accel_body: Vector3::zeros(),
                has_accel: false,
                dt_sec: 0.0,
                sample_count: samples.len(),
                valid: false,
            };
        }

        let (has_accel, mean_accel_body) = if accel_count > 0 {
            (true, accel_sum / (accel_count as f64))
        } else {
            (false, Vector3::zeros())
        };

        let delta_rot_rect0 = self.r_rect0_from_body * delta_r * self.r_body_from_rect0;
        ImuPreintegrationResult {
            delta_rot_body: delta_r,
            delta_rot_rect0,
            mean_accel_body,
            has_accel,
            dt_sec: total_dt,
            sample_count: samples.len(),
            valid: true,
        }
    }

    /// Computes a 2-DoF gravity-aligned roll/pitch prior rotation `R_world_from_rect0`
    /// orthogonal to yaw whenever specific force is close to 1g (low linear acceleration).
    #[must_use]
    pub fn apply_gravity_tilt_prior(
        &self,
        pred_r_world_from_rect0: &Matrix3<f64>,
        preint: &ImuPreintegrationResult,
        gain: f64,
    ) -> Matrix3<f64> {
        let Some(u_world) = self.gravity_dir_rect0_world else {
            return *pred_r_world_from_rect0;
        };
        if !preint.has_accel {
            return *pred_r_world_from_rect0;
        }
        let mag = preint.mean_accel_body.norm();
        if (mag - self.gravity_mag_m_s2).abs() > 0.90 || mag < 1.0 {
            return *pred_r_world_from_rect0;
        }
        let u_meas_rect0 = self.r_rect0_from_body * (preint.mean_accel_body / mag);
        let u_pred_rect0 = pred_r_world_from_rect0.transpose() * u_world;

        // delta_theta = u_meas x u_pred rotates predicted up vector toward measured gravity-up
        let tilt_err = u_meas_rect0.cross(&u_pred_rect0);
        let err_norm = tilt_err.norm();
        if !(1e-6..=0.35).contains(&err_norm) {
            return *pred_r_world_from_rect0;
        }
        let step = tilt_err * gain.clamp(0.0, 0.25);
        (*pred_r_world_from_rect0) * so3_exp(step)
    }

    pub fn update_bias_from_visual_delta(
        &mut self,
        preint: &ImuPreintegrationResult,
        vis_delta_rot_rect0: &Matrix3<f64>,
        inliers: usize,
    ) {
        if !preint.valid || preint.dt_sec < 0.01 || inliers < 25 {
            return;
        }
        let vis_delta_body =
            self.r_body_from_rect0 * (*vis_delta_rot_rect0) * self.r_rect0_from_body;
        let err_rot = preint.delta_rot_body.transpose() * vis_delta_body;
        let err_vec = so3_log(&err_rot);
        let d_bg = -err_vec / preint.dt_sec;
        if d_bg.norm() > 0.25 {
            return;
        }
        let alpha = if self.bias_initialized { 0.025 } else { 0.15 };
        let step = d_bg * alpha;
        let max_step = 0.005;
        let step_norm = step.norm();
        if step_norm > max_step {
            self.gyro_bias += step * (max_step / step_norm);
        } else {
            self.gyro_bias += step;
        }
        self.bias_initialized = true;
    }
}
