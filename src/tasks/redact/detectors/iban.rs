//! ISO 13616 account identifiers. The national BBAN character layouts below
//! are derived from the SWIFT IBAN Registry, release 103 (September 2026).
//! The longest electronic form is 34 characters (42 bytes when grouped).
//! No allocation, locale folding or change to original-source coordinates.

#[derive(Clone, Copy)]
enum Class { Digit, Letter, Alnum }

impl Class {
    fn accepts(self, byte: u8) -> bool {
        match self {
            Self::Digit => byte.is_ascii_digit(),
            Self::Letter => byte.is_ascii_uppercase(),
            Self::Alnum => byte.is_ascii_alphanumeric(),
        }
    }
}

fn national_layout(country: &[u8; 2]) -> Option<&'static [(u8, Class)]> {
    use Class::{Alnum, Digit, Letter};
    // Each run specifies its length and alphabet after the four-character
    // IBAN header. Adjacent runs with the same alphabet are coalesced.
    Some(match country {
        b"AD" => &[(8, Digit), (12, Alnum)],
        b"AE" | b"IL" | b"SO" | b"TL" => &[(19, Digit)],
        b"AL" | b"CY" => &[(8, Digit), (16, Alnum)],
        b"AT" | b"BA" | b"EE" | b"LT" | b"MN" | b"XK" => &[(16, Digit)],
        b"AZ" => &[(4, Letter), (20, Alnum)],
        b"BE" => &[(12, Digit)],
        b"BG" => &[(4, Letter), (6, Digit), (8, Alnum)],
        b"BH" => &[(4, Letter), (14, Alnum)],
        b"BI" | b"DJ" | b"MR" => &[(23, Digit)],
        b"BR" => &[(8, Alnum), (15, Digit), (2, Alnum)],
        b"BY" => &[(4, Alnum), (4, Digit), (16, Alnum)],
        b"CH" | b"LI" => &[(5, Digit), (12, Alnum)],
        b"CR" | b"DE" | b"ME" | b"RS" | b"VA" => &[(18, Digit)],
        b"CZ" | b"ES" | b"SE" | b"SK" | b"TN" => &[(20, Digit)],
        b"DK" | b"FI" | b"FO" | b"GL" | b"SD" => &[(14, Digit)],
        b"DO" => &[(4, Alnum), (20, Digit)],
        b"EG" => &[(25, Digit)],
        b"FK" => &[(2, Letter), (12, Digit)],
        b"FR" | b"MC" => &[(10, Digit), (11, Alnum), (2, Digit)],
        b"GB" | b"IE" => &[(4, Letter), (14, Digit)],
        b"GE" => &[(2, Letter), (16, Digit)],
        b"GI" => &[(4, Letter), (15, Alnum)],
        b"GR" => &[(7, Digit), (16, Alnum)],
        b"GT" => &[(24, Alnum)],
        b"HN" | b"NI" | b"SV" => &[(4, Letter), (20, Digit)],
        b"HR" => &[(17, Digit)],
        b"HU" | b"PL" => &[(24, Digit)],
        b"IQ" => &[(4, Letter), (15, Digit)],
        b"IS" => &[(22, Digit)],
        b"IT" | b"SM" => &[(1, Letter), (10, Digit), (12, Alnum)],
        b"JO" | b"YE" => &[(4, Letter), (4, Digit), (18, Alnum)],
        b"KW" => &[(4, Letter), (22, Alnum)],
        b"KZ" | b"LU" => &[(3, Digit), (13, Alnum)],
        b"LB" => &[(4, Digit), (20, Alnum)],
        b"LC" => &[(4, Letter), (24, Alnum)],
        b"LV" => &[(4, Letter), (13, Alnum)],
        b"LY" | b"PT" | b"ST" => &[(21, Digit)],
        b"MD" => &[(20, Alnum)],
        b"MK" => &[(3, Digit), (10, Alnum), (2, Digit)],
        b"MT" => &[(4, Letter), (5, Digit), (18, Alnum)],
        b"MU" => &[(4, Letter), (19, Digit), (3, Letter)],
        b"NL" => &[(4, Letter), (10, Digit)],
        b"NO" => &[(11, Digit)],
        b"OM" => &[(3, Digit), (16, Alnum)],
        b"PK" | b"RO" => &[(4, Letter), (16, Alnum)],
        b"PS" | b"QA" => &[(4, Letter), (21, Alnum)],
        b"RU" => &[(14, Digit), (15, Alnum)],
        b"SA" => &[(2, Digit), (18, Alnum)],
        b"SC" => &[(4, Letter), (20, Digit), (3, Letter)],
        b"SI" => &[(15, Digit)],
        b"TR" => &[(6, Digit), (16, Alnum)],
        b"UA" => &[(6, Digit), (19, Alnum)],
        b"VG" => &[(4, Letter), (16, Digit)],
        _ => return None,
    })
}

fn checksum_step(remainder: u16, byte: u8) -> u16 {
    if byte.is_ascii_digit() {
        (10 * remainder + u16::from(byte - b'0')) % 97
    } else {
        (100 * remainder + u16::from(byte - b'A' + 10)) % 97
    }
}

/// Return the length of one complete account identifier at an admitted word
/// boundary. In print form every fourth character requires a single space.
pub(super) fn match_len(bytes: &[u8]) -> Option<usize> {
    let header = bytes.first_chunk::<4>()?.map(|byte| byte.to_ascii_uppercase());
    if !header[2..].iter().all(u8::is_ascii_digit) { return None; }
    let check_digits = (header[2] - b'0') * 10 + (header[3] - b'0');
    if !(2..=98).contains(&check_digits) { return None; }
    let layout = national_layout(&[header[0], header[1]])?;
    let grouped = bytes.get(4) == Some(&b' ');
    let mut offset = 4;
    let mut characters = 4;
    let mut remainder = 0;
    for &(length, class) in layout {
        for _ in 0..length {
            if grouped && characters % 4 == 0 {
                if bytes.get(offset) != Some(&b' ') { return None; }
                offset += 1;
            }
            let byte = bytes.get(offset)?.to_ascii_uppercase();
            if !class.accepts(byte) { return None; }
            remainder = checksum_step(remainder, byte);
            offset += 1;
            characters += 1;
        }
    }
    if bytes.get(offset).is_some_and(|&b| b == b'_' || b.is_ascii_alphanumeric()) {
        return None;
    }
    // MOD 97-10 processes the body first and the four header bytes last.
    for byte in header { remainder = checksum_step(remainder, byte); }
    (remainder == 1).then_some(offset)
}
