use super::{DualProofKind, SparseRealSe3Ldlt};
use nalgebra::{Matrix3, Vector3};

#[test]
#[allow(clippy::print_stdout, clippy::unwrap_used)]
fn factor_dimensions() {
    let eye = Matrix3::<f64>::identity();
    let z = Vector3::<f64>::zeros();
    let mut ldlt = SparseRealSe3Ldlt::new();
    for (shift, short) in [(1.0e-4, false), (1.0e-9, false), (1.0e-9, true)] {
        let mut prep = ldlt
            .prepare_se3_with_ba_symbolic(
                2,
                1,
                false,
                &[0],
                &[1],
                &[eye],
                &[z],
                &[1.],
                &[1.],
                &[],
                &[Vector3::new(0., 0., -1.); 2],
                &[0.; 2],
                &[eye * 1.0e-5; 2],
                0.,
                shift,
                0.,
                0.,
                true,
            )
            .unwrap();
        let original = prep.dim();
        assert_eq!(original, 7);
        if short {
            prep.dim = 4;
        }
        let tested = prep.dim();
        let result = ldlt.factorize_prepared_numeric(prep, None);
        if short {
            assert!(matches!(result, DualProofKind::Uncertified { .. }));
        } else {
            assert_eq!(result.is_exact_certified(), shift > 1.0e-5);
        }
        println!(
            "factor shift={shift} prepared={original} checked={tested} result={result:?}",
        );
    }
}

#[test]
fn rejects_exhausted_arena() {
    let mut ldlt = SparseRealSe3Ldlt::new();
    ldlt.arena_id = 0;
    let r = Matrix3::identity();
    let z = Vector3::zeros();
    let result = ldlt.factor_se3_augmented(
        2,
        1,
        false,
        &[0],
        &[1],
        &[r],
        &[z],
        &[1.],
        &[1.],
        &[],
        &[],
        &[Matrix3::zeros(); 2],
        0.,
        1e-4,
        true,
        None,
    );
    assert!(!result.is_exact_certified());
}
