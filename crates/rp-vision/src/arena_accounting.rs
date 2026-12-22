//! Exact, exhaustive capacity accounting for every pre-allocated heap buffer in `rp-vision`
//! (`#![forbid(unsafe_code)]`, zero heuristic estimates).

use std::mem::size_of;
use std::thread::JoinHandle;

use nalgebra::{Matrix3, Point3};
use rp_domain::{BriefDescriptor, Keypoint, Pose3};

use crate::cam1_bridge::Cam1BridgeState;
use crate::cert_pcm::{PcmLoopEntry, PcmLoopFilter};
use crate::cert_viba::{CertViBaCertifier, CovisSchurEdge};
use crate::certivio::CertiVioState;
use crate::global_ba::{GlobalLoopBa, GlobalLoopBundle};
use crate::local_ba::{LmSchurRecord, LocalBaScratch, MapLandmark};
use crate::local_map::LocalMapState;
use crate::mono_triang::{MonoTrack, MonoTriangPool};
use crate::multiview_loop::{MultiViewLoopMatcher, SuperFeature};
use crate::neko_dual::NekoDualCertifier;
use crate::neko_slice::NekoSliceScheduler;
use crate::neko_slice_ops::FrozenKfSnapshot;
use crate::neuro_place::{
    LiveNeuroPlaceEngine, LiveNeuroProposalRecord, NEURO_PLACE_DIM, NeuroLoopVerifyScratch,
    NeuroPlaceEncoder, NeuroVprRing,
};
use crate::parallel::{DeterministicPool, KltTrackJob, PoolInner, WorkerSlot};
use crate::parallel_place::PlaceCandVerified;
use crate::parallel_world::CandSpatialGrid;
use crate::photometric::{PhotoKeyframe, PhotoLoopDb, PhotoThumbnail, PhotometricPlaceDb};
use crate::place_db::{LSH_KF_WORDS, PlaceDb, PlaceKeyframe};
use crate::pnp::StereoObservation;
use crate::submap_icp::SubmapIcpCloser;
use crate::undistort::{LutEntry, StereoRectifier, UndistortLut};
use crate::vi_ba::{ViBaScratch, ViLmRecord};
use crate::vi_marg::ViMargPrior;
use crate::world_map::{WorldLandmark, WorldMap, WorldMapMatch};

#[inline]
fn vec_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity() * size_of::<T>()
}

impl NekoDualCertifier {
    /// Exact pre-allocated static heap footprint across ALL 38 vectors + `SparseHermitianLdlt`.
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        (self.e_from.capacity() + self.e_to.capacity()) * size_of::<u16>()
            + (self.e_u.capacity()
                + self.e_dp.capacity()
                + self.u_hat.capacity()
                + self.u_trial.capacity()
                + self.p_hat.capacity()
                + self.grad_u.capacity()
                + self.tau_w.capacity()
                + self.lt_rhs.capacity()
                + self.lt_x.capacity()
                + self.lt_r.capacity()
                + self.lt_z.capacity()
                + self.lt_p.capacity()
                + self.lt_ap.capacity()
                + self.si_p.capacity()
                + self.si_ap.capacity()
                + self.lanczos_v.capacity()
                + self.lanczos_w.capacity()
                + self.ritz_vec.capacity()
                + self.tmp_src.capacity()
                + self.tmp_out.capacity()
                + self.u_best_esc.capacity())
                * size_of::<[f64; 2]>()
            + (self.e_kappa.capacity()
                + self.e_tau.capacity()
                + self.lambda.capacity()
                + self.d_theta.capacity()
                + self.g_theta.capacity()
                + self.prev_g_theta.capacity()
                + self.z_theta.capacity()
                + self.k_sub.capacity()
                + self.k_w.capacity()
                + self.tau_diag.capacity()
                + self.tau_sub.capacity()
                + self.tau_s_inv.capacity()
                + self.s_diag.capacity()
                + self.s_s_inv.capacity())
                * size_of::<f64>()
            + vec_bytes::<Matrix3<f64>>(&self.r_tilts)
            + self.ldlt.static_arena_bytes()
    }
}

impl CertViBaCertifier {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<u32>(&self.lm_host_obs)
            + vec_bytes::<u32>(&self.hash_keys)
            + vec_bytes::<u16>(&self.hash_vals)
            + vec_bytes::<CovisSchurEdge>(&self.covis_edges)
    }
}

impl SubmapIcpCloser {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<[f32; 3]>(&self.target_pts)
            + vec_bytes::<[f32; 3]>(&self.source_pts)
            + vec_bytes::<u64>(&self.voxel_keys)
            + vec_bytes::<u16>(&self.voxel_vals)
            + vec_bytes::<u8>(&self.tgt_hit)
            + vec_bytes::<u8>(&self.chamfer)
    }
}

impl MultiViewLoopMatcher {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<SuperFeature>(&self.super_feats)
            + vec_bytes::<(Point3<f64>, Point3<f64>)>(&self.match_pairs)
            + vec_bytes::<StereoObservation>(&self.match_obs)
            + vec_bytes::<u16>(&self.match_sba_ids)
            + vec_bytes::<u8>(&self.pnp_mask)
            + vec_bytes::<u16>(&self.kf_votes)
    }
}

impl GlobalLoopBa {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<GlobalLoopBundle>(&self.bundles)
            + vec_bytes::<StereoObservation>(&self.scratch_obs)
            + vec_bytes::<u8>(&self.scratch_mask)
    }
}

impl PcmLoopFilter {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<Pose3>(&self.odom_wc)
            + vec_bytes::<f64>(&self.odom_arc_m)
            + vec_bytes::<PcmLoopEntry>(&self.entries)
    }
}

impl ViBaScratch {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<f64>(&self.s_mat)
            + vec_bytes::<f64>(&self.chol_l)
            + vec_bytes::<f64>(&self.chunk_s_mat)
            + vec_bytes::<ViLmRecord>(&self.chunk_records)
            + vec_bytes::<ViLmRecord>(&self.lm_records)
            + vec_bytes::<Point3<f64>>(&self.cand_pts)
            + vec_bytes::<u8>(&self.lm_touched)
    }
}

impl ViMargPrior {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<f64>(&self.h_prior)
            + vec_bytes::<f64>(&self.h_full)
            + vec_bytes::<f64>(&self.h_mm_inv_h_mk)
    }
}

impl LocalBaScratch {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<f64>(&self.s_mat)
            + vec_bytes::<f64>(&self.chol_l)
            + vec_bytes::<LmSchurRecord>(&self.lm_records)
            + vec_bytes::<Point3<f64>>(&self.cand_pts)
            + vec_bytes::<u8>(&self.lm_touched)
    }
}

impl MonoTriangPool {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<MonoTrack>(&self.tracks)
    }
}

impl Cam1BridgeState {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<(f32, f32, bool)>(&self.right_tracks)
    }
}

impl CandSpatialGrid {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<u16>(&self.indices)
    }
}

impl WorldMap {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<WorldLandmark>(&self.landmarks)
            + vec_bytes::<u16>(&self.voxel_heads)
            + vec_bytes::<u16>(&self.voxel_next)
            + vec_bytes::<BriefDescriptor>(&self.cand_descs)
            + vec_bytes::<u8>(&self.cand_used)
            + self.cand_grid.static_arena_bytes()
            + vec_bytes::<Keypoint>(&self.hit_kps)
            + vec_bytes::<Option<f64>>(&self.hit_hints)
            + vec_bytes::<Option<f64>>(&self.hit_disps)
    }
}

impl NeuroPlaceEncoder {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<f32>(&self.w1) + vec_bytes::<f32>(&self.w2)
    }
}

impl NeuroVprRing {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<[f32; NEURO_PLACE_DIM]>(&self.embs) + vec_bytes::<u16>(&self.pg_idxs)
    }
}

impl NeuroLoopVerifyScratch {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<StereoObservation>(&self.match_obs)
            + vec_bytes::<(Point3<f64>, Point3<f64>)>(&self.match_pairs)
            + vec_bytes::<u8>(&self.pnp_mask)
    }
}

impl LiveNeuroPlaceEngine {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        self.encoder.static_arena_bytes()
            + self.ring.static_arena_bytes()
            + self.scratch.static_arena_bytes()
            + vec_bytes::<LiveNeuroProposalRecord>(&self.proposal_log)
    }
}

impl PhotometricPlaceDb {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<PhotoThumbnail>(&self.entries)
    }
}

impl PhotoLoopDb {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<PhotoKeyframe>(&self.keyframes)
    }
}

impl PlaceDb {
    /// Complete pre-allocated static heap footprint of `PlaceDb` (LSH + neural + photometric DBs).
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<PlaceKeyframe>(&self.keyframes)
            + self.neuro_vpr.static_arena_bytes()
            + vec_bytes::<[u64; LSH_KF_WORDS]>(&self.bucket_bits)
            + vec_bytes::<u16>(&self.bucket_len)
            + vec_bytes::<u32>(&self.kf_votes)
            + vec_bytes::<Keypoint>(&self.query_kps)
            + vec_bytes::<BriefDescriptor>(&self.query_descs)
            + vec_bytes::<Keypoint>(&self.enrich_kps)
            + vec_bytes::<Option<f64>>(&self.enrich_disps)
            + vec_bytes::<StereoObservation>(&self.match_obs)
            + vec_bytes::<(Point3<f64>, Point3<f64>)>(&self.match_curr_pts)
            + vec_bytes::<u8>(&self.pnp_mask)
            + vec_bytes::<Result<PlaceCandVerified, u8>>(&self.cand_results)
            + self.photo_db.static_arena_bytes()
            + self.photo_loop_db.static_arena_bytes()
    }
}

impl FrozenKfSnapshot {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        self.left_l0.as_slice().len()
            + self.right_l0.as_slice().len()
            + self.half.static_arena_bytes()
            + vec_bytes::<Keypoint>(&self.candidates)
            + vec_bytes::<MapLandmark>(&self.landmarks)
            + vec_bytes::<StereoObservation>(&self.covis_obs)
    }
}

impl NekoSliceScheduler {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        self.active.static_arena_bytes()
            + self.queued.static_arena_bytes()
            + self.evicted.static_arena_bytes()
    }
}

impl UndistortLut {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<LutEntry>(&self.entries)
    }
}

impl StereoRectifier {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        self.left_lut.static_arena_bytes() + self.right_lut.static_arena_bytes()
    }
}

impl WorkerSlot {
    #[must_use]
    pub(crate) fn static_arena_bytes(&self) -> usize {
        vec_bytes::<u8>(&self.stripe_pixels)
            + vec_bytes::<u8>(&self.stripe_right)
            + vec_bytes::<u8>(&self.stripe_l1)
            + vec_bytes::<KltTrackJob>(&self.klt_jobs)
            + vec_bytes::<u16>(&self.stripe_fast_scores)
            + vec_bytes::<Option<f64>>(&self.disp_out)
            + vec_bytes::<f64>(&self.viba_s_mat)
            + vec_bytes::<ViLmRecord>(&self.viba_records)
            + vec_bytes::<BriefDescriptor>(&self.brief_out)
            + vec_bytes::<StereoObservation>(&self.place_obs)
            + vec_bytes::<(Point3<f64>, Point3<f64>)>(&self.place_curr_pts)
            + vec_bytes::<u8>(&self.place_pnp_mask)
            + vec_bytes::<Result<PlaceCandVerified, u8>>(&self.place_results)
    }
}

impl DeterministicPool {
    /// Complete pre-allocated static heap footprint of the deterministic multi-core pool.
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        let mut total = vec_bytes::<JoinHandle<()>>(&self.workers);
        if let Some(ref inner) = self.inner {
            total += size_of::<PoolInner>();
            if let Ok(sh) = inner.shared.read() {
                total += sh.left_lut.as_ref().map_or(0, UndistortLut::static_arena_bytes);
                total += sh.right_lut.as_ref().map_or(0, UndistortLut::static_arena_bytes);
                total += vec_bytes::<u8>(&sh.raw_left)
                    + vec_bytes::<u8>(&sh.raw_right)
                    + sh.prev_left_l0.as_slice().len()
                    + sh.prev_left_half.static_arena_bytes()
                    + sh.curr_left_l0.as_slice().len()
                    + sh.curr_left_half.static_arena_bytes()
                    + sh.curr_right_l0.as_slice().len()
                    + vec_bytes::<Keypoint>(&sh.disp_kps)
                    + vec_bytes::<Option<f64>>(&sh.disp_hints)
                    + vec_bytes::<MapLandmark>(&sh.viba_landmarks)
                    + vec_bytes::<Keypoint>(&sh.brief_kps)
                    + vec_bytes::<PlaceKeyframe>(&sh.place_cands)
                    + vec_bytes::<Keypoint>(&sh.place_query_kps)
                    + vec_bytes::<BriefDescriptor>(&sh.place_query_descs)
                    + sh.place_left_l0.as_slice().len()
                    + sh.place_right_l0.as_slice().len();
            }
            for slot_mu in &inner.slots {
                if let Ok(slot) = slot_mu.lock() {
                    total += slot.static_arena_bytes();
                }
            }
        }
        total
    }
}

impl CertiVioState {
    /// Complete pre-allocated static heap footprint across all 15 `CertiVioState` subsystems.
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        self.vi_ba_scratch.static_arena_bytes()
            + self.vi_marg.static_arena_bytes()
            + self.place_db.static_arena_bytes()
            + self.pose_graph.static_arena_bytes()
            + self.global_ba.static_arena_bytes()
            + self.global_sba.static_arena_bytes()
            + self.submap_icp.static_arena_bytes()
            + self.multiview_loop.static_arena_bytes()
            + self.neko_dual.static_arena_bytes()
            + self.cert_viba.static_arena_bytes()
            + self.cert_se3.ldlt_static_bytes()
            + self.cert_ba_se3.ldlt_static_bytes()
            + self.pcm.static_arena_bytes()
            + self.mono_pool.static_arena_bytes()
    }
}

impl LocalMapState {
    /// Complete pre-allocated static heap footprint across `LocalMapState` and all owned subsystems.
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        vec_bytes::<MapLandmark>(&self.landmarks)
            + vec_bytes::<StereoObservation>(&self.pnp_obs)
            + vec_bytes::<u8>(&self.pnp_mask)
            + self.ba_scratch.static_arena_bytes()
            + self.certivio.static_arena_bytes()
            + self.neko_slice.static_arena_bytes()
            + self.cam1_bridge.static_arena_bytes()
            + self.world_map.static_arena_bytes()
            + vec_bytes::<WorldMapMatch>(&self.reobs_matches)
            + vec_bytes::<StereoObservation>(&self.reobs_obs)
            + vec_bytes::<u8>(&self.reobs_mask)
            + vec_bytes::<Option<f64>>(&self.disp_cache)
            + vec_bytes::<Keypoint>(&self.filtered_cands)
    }
}
