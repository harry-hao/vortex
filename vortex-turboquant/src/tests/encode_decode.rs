// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use rstest::rstest;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ExtensionArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::extension::ExtensionArrayExt;
use vortex_array::arrays::fixed_size_list::FixedSizeListArrayExt;
use vortex_array::arrays::scalar_fn::ScalarFnArrayExt;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;

use super::execute_tq_decode;
use super::execute_tq_encode;
use super::f32_vector_array;
use super::test_session;
use super::turboquant_storage;
use super::vector_array;
use super::vector_element_ptype;
use super::vector_validity;
use super::vector_values_f32;
use crate::TurboQuantConfig;
use crate::centroids::compute_or_get_centroids;
use crate::vector::normalize::tq_normalize_as_l2_denorm;

#[rstest]
#[case::zero_bits(0, 42, 3)]
#[case::too_many_bits(9, 42, 3)]
#[case::zero_rounds(2, 42, 0)]
fn config_rejects_invalid_values(#[case] bit_width: u8, #[case] seed: u64, #[case] num_rounds: u8) {
    assert!(TurboQuantConfig::try_new(bit_width, seed, num_rounds, false).is_err());
}

#[test]
fn encode_rejects_non_vector_input() {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let input = PrimitiveArray::new::<f32>(Buffer::copy_from([1.0, 2.0]), Validity::NonNullable)
        .into_array();

    assert!(execute_tq_encode(input, &TurboQuantConfig::default(), &mut ctx).is_err());
}

#[test]
fn encode_rejects_small_dimensions() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let input = f32_vector_array(127, 1, 1.0, Validity::NonNullable)?;

    assert!(execute_tq_encode(input, &TurboQuantConfig::default(), &mut ctx).is_err());
    Ok(())
}

#[test]
fn encode_rejects_padded_dimension_overflow() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let input = vector_array::<f32>(2_147_483_649, &[], Validity::NonNullable)?;

    assert!(execute_tq_encode(input, &TurboQuantConfig::default(), &mut ctx).is_err());
    Ok(())
}

#[test]
fn centroid_cache_is_deterministic() -> VortexResult<()> {
    let first = compute_or_get_centroids(128, 3)?;
    let second = compute_or_get_centroids(128, 3)?;

    assert_eq!(first.as_slice(), second.as_slice());
    Ok(())
}

#[test]
fn encode_decode_empty_vectors() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let input = vector_array::<f32>(128, &[], Validity::NonNullable)?;

    let encoded = execute_tq_encode(input, &TurboQuantConfig::default(), &mut ctx)?;
    let decoded = execute_tq_decode(encoded, &mut ctx)?;

    assert!(decoded.is_empty());
    Ok(())
}

#[test]
fn encode_stores_norms_and_struct_validity() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let validity = Validity::from_iter([true, false, true]);
    let input = f32_vector_array(128, 3, 0.25, validity)?;

    let config = TurboQuantConfig::try_new(3, 1, 2, false)?;
    let encoded = execute_tq_encode(input, &config, &mut ctx)?;
    let storage = turboquant_storage(encoded, &mut ctx)?;
    let mask = storage.struct_validity().execute_mask(3, &mut ctx)?;
    let norms: PrimitiveArray = storage
        .unmasked_field_by_name("norms")?
        .clone()
        .execute(&mut ctx)?;
    let codes: FixedSizeListArray = storage
        .unmasked_field_by_name("codes")?
        .clone()
        .execute(&mut ctx)?;

    assert!(mask.value(0));
    assert!(!mask.value(1));
    assert!(mask.value(2));
    assert_eq!(norms.validity()?.nullability(), Nullability::Nullable);
    assert_eq!(codes.validity()?.nullability(), Nullability::Nullable);

    let norms_validity = norms.validity()?.execute_mask(3, &mut ctx)?;
    let codes_validity = codes.validity()?.execute_mask(3, &mut ctx)?;
    assert!(norms_validity.value(0));
    assert!(!norms_validity.value(1));
    assert!(norms_validity.value(2));
    assert!(codes_validity.value(0));
    assert!(!codes_validity.value(1));
    assert!(codes_validity.value(2));

    let codes_values: PrimitiveArray = codes.elements().clone().execute(&mut ctx)?;
    assert!(
        codes_values.as_slice::<u8>()[128..256]
            .iter()
            .all(|&code| code == 0)
    );
    Ok(())
}

#[test]
fn normalize_as_l2_denorm_preserves_child_validity() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let mut values = vec![0.0f32; 3 * 128];
    values[0] = 3.0;
    values[1] = 4.0;
    values[128..256].fill(13.0);
    values[256] = 1.0;
    let input = vector_array(128, &values, Validity::from_iter([true, false, true]))?;

    let l2_denorm = tq_normalize_as_l2_denorm(input, &mut ctx)?;
    let normalized = l2_denorm.child_at(0).clone();
    let norms = l2_denorm.child_at(1).clone();

    let normalized_ext: ExtensionArray = normalized.execute(&mut ctx)?;
    let normalized_fsl: FixedSizeListArray =
        normalized_ext.storage_array().clone().execute(&mut ctx)?;
    let normalized_values: PrimitiveArray = normalized_fsl.elements().clone().execute(&mut ctx)?;
    let norms: PrimitiveArray = norms.execute(&mut ctx)?;
    let normalized_validity = normalized_fsl.validity()?.execute_mask(3, &mut ctx)?;
    let norms_validity = norms.validity()?.execute_mask(3, &mut ctx)?;

    assert!(normalized_validity.value(0));
    assert!(!normalized_validity.value(1));
    assert!(normalized_validity.value(2));
    assert!(norms_validity.value(0));
    assert!(!norms_validity.value(1));
    assert!(norms_validity.value(2));
    assert_eq!(norms.validity()?.nullability(), Nullability::Nullable);
    assert_eq!(norms.as_slice::<f32>()[0], 5.0);
    assert!(
        normalized_values.as_slice::<f32>()[128..256]
            .iter()
            .all(|&value| value == 0.0)
    );
    Ok(())
}

#[test]
fn encode_decode_preserves_nulls_and_zero_norm_rows() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let mut values = vec![0.0f32; 3 * 128];
    values[0] = 3.0;
    values[1] = 4.0;
    values[256] = 1.0;
    values[257] = -1.0;
    let input = vector_array(128, &values, Validity::from_iter([true, true, false]))?;

    let encoded = execute_tq_encode(input, &TurboQuantConfig::default(), &mut ctx)?;
    let decoded = execute_tq_decode(encoded, &mut ctx)?;
    let output = vector_values_f32(decoded.clone(), &mut ctx)?;
    let validity = vector_validity(decoded, &mut ctx)?.execute_mask(3, &mut ctx)?;

    assert!(validity.value(0));
    assert!(validity.value(1));
    assert!(!validity.value(2));
    assert!(output[128..256].iter().all(|&v| v == 0.0));
    Ok(())
}

#[rstest]
#[case::f16(PType::F16)]
#[case::f64(PType::F64)]
fn encode_decode_supports_non_f32_inputs(#[case] ptype: PType) -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let config = TurboQuantConfig::try_new(3, 42, 3, false)?;

    match ptype {
        PType::F16 => {
            let values = (0..2 * 128)
                .map(|i| half::f16::from_f32(((i % 17) as f32 - 8.0) * 0.25))
                .collect::<Vec<_>>();
            let input = vector_array(128, &values, Validity::NonNullable)?;
            let encoded = execute_tq_encode(input, &config, &mut ctx)?;
            let decoded = execute_tq_decode(encoded, &mut ctx)?;
            let ext: ExtensionArray = decoded.execute(&mut ctx)?;
            assert_eq!(vector_element_ptype(&ext)?, PType::F16);
        }
        PType::F64 => {
            let values = (0..2 * 128)
                .map(|i| ((i % 17) as f64 - 8.0) * 0.25)
                .collect::<Vec<_>>();
            let input = vector_array(128, &values, Validity::NonNullable)?;
            let encoded = execute_tq_encode(input, &config, &mut ctx)?;
            let decoded = execute_tq_decode(encoded, &mut ctx)?;
            let ext: ExtensionArray = decoded.execute(&mut ctx)?;
            assert_eq!(vector_element_ptype(&ext)?, PType::F64);
        }
        _ => unreachable!("test only passes f16/f64"),
    }
    Ok(())
}

#[test]
fn decode_scales_by_stored_norms() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let base = f32_vector_array(128, 1, 0.5, Validity::NonNullable)?;
    let scaled = f32_vector_array(128, 1, 1.0, Validity::NonNullable)?;
    let config = TurboQuantConfig::try_new(2, 99, 3, false)?;

    let base_values = vector_values_f32(
        execute_tq_decode(execute_tq_encode(base, &config, &mut ctx)?, &mut ctx)?,
        &mut ctx,
    )?;
    let scaled_values = vector_values_f32(
        execute_tq_decode(execute_tq_encode(scaled, &config, &mut ctx)?, &mut ctx)?,
        &mut ctx,
    )?;

    for (base, scaled) in base_values.iter().zip(scaled_values.iter()) {
        assert!((*scaled - 2.0 * *base).abs() < 1e-5);
    }
    Ok(())
}

#[test]
fn encode_with_drop_norms_stores_constant_in_norms_field() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    let input = f32_vector_array(128, 4, 0.5, Validity::from_iter([true, true, false, true]))?;
    let config = TurboQuantConfig::try_new(4, 7, 3, true)?;

    let encoded = execute_tq_encode(input, &config, &mut ctx)?;
    let storage = turboquant_storage(encoded, &mut ctx)?;
    let norms_field = storage.unmasked_field_by_name("norms")?.clone();

    let constant_scalar = norms_field
        .as_opt::<Constant>()
        .map(|c| c.scalar().clone())
        .expect("drop_norms = true should leave the norms field as a ConstantArray");
    let one = constant_scalar
        .as_primitive_opt()
        .and_then(|p| p.as_::<f32>())
        .expect("constant norms scalar must be a primitive f32");
    assert!((one - 1.0).abs() < f32::EPSILON);
    Ok(())
}

#[test]
fn decode_with_drop_norms_yields_unit_norm_directions() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();
    // Mix of magnitudes well away from 1.0 to confirm the magnitude is permanently lost.
    let big = f32_vector_array(128, 2, 5.0, Validity::NonNullable)?;
    let config = TurboQuantConfig::try_new(8, 17, 3, true)?;

    let decoded = execute_tq_decode(execute_tq_encode(big, &config, &mut ctx)?, &mut ctx)?;
    let values = vector_values_f32(decoded, &mut ctx)?;

    for row in 0..2 {
        let norm_sq: f32 = values[row * 128..(row + 1) * 128]
            .iter()
            .map(|v| v * v)
            .sum();
        // Quantization at 8 bits + SORF inverse keep us close to unit norm but not exactly.
        assert!(
            (norm_sq - 1.0).abs() < 0.05,
            "row {row} norm^2 = {norm_sq}, expected ~1.0",
        );
    }
    Ok(())
}

#[test]
fn drop_norms_preserves_direction_for_pre_normalized_input() -> VortexResult<()> {
    let session = test_session();
    let mut ctx = session.create_execution_ctx();

    // Pre-normalize a row so the two configs see the same direction.
    let raw = (0..128)
        .map(|i| (i as f32 - 63.5) * 0.1)
        .collect::<Vec<_>>();
    let norm = raw.iter().map(|v| v * v).sum::<f32>().sqrt();
    let unit_values = raw.iter().map(|v| v / norm).collect::<Vec<_>>();
    let unit_input = vector_array(128, &unit_values, Validity::NonNullable)?;
    let scaled_input = vector_array(
        128,
        &raw.iter().map(|v| v * 3.5).collect::<Vec<_>>(),
        Validity::NonNullable,
    )?;

    let keep = TurboQuantConfig::try_new(8, 1, 3, false)?;
    let drop = TurboQuantConfig::try_new(8, 1, 3, true)?;

    let keep_decoded = vector_values_f32(
        execute_tq_decode(execute_tq_encode(unit_input, &keep, &mut ctx)?, &mut ctx)?,
        &mut ctx,
    )?;
    let drop_decoded = vector_values_f32(
        execute_tq_decode(execute_tq_encode(scaled_input, &drop, &mut ctx)?, &mut ctx)?,
        &mut ctx,
    )?;

    // Both paths land on roughly the same unit direction, so cosine similarity between any
    // query vector and the decoded row is preserved across the flag.
    for (k, d) in keep_decoded.iter().zip(drop_decoded.iter()) {
        assert!(
            (k - d).abs() < 1e-4,
            "direction mismatch: keep={k}, drop={d}",
        );
    }
    Ok(())
}
