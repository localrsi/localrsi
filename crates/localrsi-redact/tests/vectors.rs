//! FR-027: spec `04` §6.7, plus the forms its text describes without a vector.
#![allow(clippy::unwrap_used)]

mod common;

use common::{extra, stream, vectors, whole};
use localrsi_redact::ByteRedactor;
use localrsi_types::redact::Redactor;

fn check(id: &str) {
    let (_, input, expected) = vectors()
        .into_iter()
        .find(|(known, ..)| *known == id)
        .unwrap();
    check_case(&input, &expected);
}

/// Output, report, idempotence, and every way to cut the input.
fn check_case(input: &str, expected: &str) {
    let (output, report) = whole(input);
    assert_eq!(output, expected, "input {input:?}");
    assert_eq!(report.is_clean(), input == expected, "input {input:?}");
    assert_eq!(report.bytes_scanned, input.len() as u64);

    // RED-04. A second pass must not even report a hit: exporters stop on one (LOG-04).
    let (again, second) = whole(&output);
    assert_eq!(again, output);
    assert!(second.is_clean(), "second pass over {output:?}: {second:?}");

    // RED-01, FR-028.
    let bytes = input.as_bytes();
    let same = |chunks: Vec<&[u8]>| {
        let (streamed, streamed_report) = stream(chunks);
        assert_eq!(String::from_utf8(streamed).unwrap(), expected, "{input:?}");
        assert_eq!(streamed_report, report);
    };
    for size in 1..=bytes.len().min(16) {
        same(bytes.chunks(size).collect());
    }
    for cut in 0..=bytes.len() {
        same(vec![&bytes[..cut], &bytes[cut..]]);
        same(vec![&bytes[..cut], &[], &bytes[cut..]]);
        // The secret starts in one stream chunk and ends many small ones later.
        let mut chunks = vec![&bytes[..cut]];
        chunks.extend(bytes[cut..].chunks(1));
        same(chunks);
    }
}

macro_rules! vector_tests {
    ($($name:ident $id:literal)*) => { $(
        #[test]
        fn $name() {
            check($id);
        }
    )* };
}

vector_tests! {
    fr_027_s01 "S01" fr_027_s02 "S02" fr_027_s03 "S03" fr_027_s04 "S04" fr_027_s05 "S05"
    fr_027_s06 "S06" fr_027_s07 "S07" fr_027_s08 "S08" fr_027_s09 "S09" fr_027_s10 "S10"
    fr_027_s11 "S11" fr_027_s12 "S12" fr_027_s13 "S13" fr_027_s14 "S14" fr_027_s15 "S15"
    fr_027_s16 "S16" fr_027_s17 "S17" fr_027_s18 "S18" fr_027_s19 "S19" fr_027_s20 "S20"
    fr_027_s21 "S21" fr_027_s22 "S22" fr_027_s23 "S23" fr_027_s24 "S24" fr_027_s25 "S25"
    fr_027_s26 "S26" fr_027_s27 "S27" fr_027_s28 "S28" fr_027_s29 "S29" fr_027_s30 "S30"
    fr_027_s31 "S31" fr_027_s32 "S32" fr_027_s33 "S33" fr_027_s34 "S34" fr_027_s35 "S35"
    fr_027_s36 "S36" fr_027_s37 "S37" fr_027_s38 "S38" fr_027_s39 "S39" fr_027_s40 "S40"
    fr_027_s41 "S41" fr_027_s42 "S42" fr_027_s43 "S43" fr_027_s44 "S44" fr_027_s45 "S45"
    fr_027_s46 "S46"
    p2_m13_s47 "S47" p2_m13_s48 "S48" p2_m13_s49 "S49" p2_m14_s50 "S50" p2_m14_s51 "S51"
    p2_m15_s52 "S52" p2_m15_s53 "S53" p2_m15_s54 "S54" p2_m15_s55 "S55" p2_m15_s56 "S56"
    p2_m16_s57 "S57" p2_m16_s58 "S58" p2_m16_s59 "S59" p2_m16_s60 "S60" p2_m16_s61 "S61"
    p2_m16_s62 "S62" p2_m16_s63 "S63" p2_m16_s64 "S64" p2_m16_s65 "S65" p2_m16_s66 "S66"
    p2_m16_s67 "S67" p2_m16_s68 "S68" p2_m16_s69 "S69" p2_m16_s70 "S70" p2_m16_s71 "S71"
    p2_m16_s72 "S72"
}

#[test]
fn fr_027_every_vector_has_a_test() {
    let ids: Vec<_> = vectors().iter().map(|(id, ..)| *id).collect();
    let expected: Vec<_> = (1..=72).map(|n| format!("S{n:02}")).collect();
    assert_eq!(ids, expected);
}

#[test]
fn fr_027_forms_without_a_vector() {
    for (input, expected) in extra() {
        check_case(&input, &expected);
    }
}

#[test]
fn fr_027_clean_text_is_borrowed() {
    let (text, report) = ByteRedactor.redact_str("max_tokens=5, see https://h/a@b");
    assert!(matches!(text, std::borrow::Cow::Borrowed(_)) && report.is_clean());
}
