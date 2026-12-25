//! Which names are secret (spec `04` §6.4, "Secret names").
//!
//! A name is split into words at `_`, `-`, `.` and changes of case. It is secret when a word of
//! the lexicon stands anywhere in it, unless its last word says that the value only describes the
//! secret, as in `token_count` or `secret_name`. The byte scanner and the JSON walker share this.

use std::borrow::Cow;

use localrsi_types::redact::SecretClass;

use crate::{
    anchors::{Anchor, lexicon_word},
    bytes::{KEY, NeedMore, View, is, is_joint},
};

/// Longest run of `_`, `-` and `.` between the parts of a lexicon word.
const MAX_JOIN: usize = 64;
/// Longest rest of a name after its lexicon word.
const MAX_REST: usize = 48;
/// Bytes read before a word to learn the word before it.
const MAX_BEFORE: usize = 32;

/// These may follow a lexicon word without a joint.
const TAILS: [&[u8]; 4] = [b"hash", b"value", b"base64", b"b64"];

/// Last words of names whose value describes a secret and is none.
const DESCRIBING: &str = "age arn at attempts bytes changed chars column columns count counts created date \
    description dir disabled enabled endpoint env error expiration expired expires expiry \
    failures field fields file filename files format help host id ids index kind label len \
    length level limit limits manager max message min missing ms name names path paths \
    placeholder policy present prompt provider rate ratio ref required resets rule rules \
    score seconds size state status stdin store strength table time title total ttl type \
    types updated uri url usage used valid var variable verified";

/// The same after `token`, which is also a unit of language models.
const DESCRIBING_TOKENS: &str = "budget class classes cost dim dims distribution embedding embeddings end entropy kl \
    lemma logit logits logprob logprobs mask of offset offsets ok per pos position positions \
    price prob probability probs range scores span spans start stream tag tags text texts \
    trace traces vocab weight weights";

/// `auth/token.rs:12` in a compiler message is a file name.
const EXTENSIONS: &str = "cpp cs csv go hpp html java js json jsx kt lock log md php py rb rs sh sql swift toml ts \
    tsv tsx txt xml yaml yml";

/// Words after which the plural `tokens` means credentials.
const TOKEN_KINDS: &str = "access api auth bearer refresh session";

/// Words before `pass` that make it an event, a stage or a filter, and words after it that make
/// it a result.
const BEFORE_PASS: &str = "all backward band by compiler double false final first forward fourth high last low max \
    min multi n next num one optimizer per previous redaction render rewrite second single \
    test tests third three total true two validation";
const AFTER_PASS: &str = "fail filter percent start through yield";

/// Whether `word` is in a list of words separated by single spaces.
fn listed(list: &str, word: &[u8]) -> bool {
    list.as_bytes()
        .split(|b| *b == b' ')
        .any(|known| known.eq_ignore_ascii_case(word))
}

/// Skips `_`, `-` and `.`.
fn skip_join(v: &View, mut i: usize) -> Result<usize, NeedMore> {
    let limit = i + MAX_JOIN;
    while i < limit && v.at(i)?.is_some_and(is_joint) {
        i += 1;
    }
    Ok(i)
}

/// The end of `word` after an optional joint, if it is there.
fn word_after(v: &View, i: usize, word: &[u8]) -> Result<Option<usize>, NeedMore> {
    let i = skip_join(v, i)?;
    Ok(v.literal(i, word)?.then_some(i + word.len()))
}

/// Whether a word that ends at `i > 0` is whole: what follows is no small letter and does not
/// continue its capitals.
fn is_word_end(v: &View, i: usize) -> Result<bool, NeedMore> {
    let Some(b) = v.at(i)? else {
        return Ok(true);
    };
    Ok(match b {
        b'a'..=b'z' => false,
        b'A'..=b'Z' => {
            // `passwordHash`, and `DBPASSWORDHash`.
            !v.buf[i - 1].is_ascii_uppercase()
                || v.at(i + 1)?.is_some_and(|b| b.is_ascii_lowercase())
        }
        _ => true,
    })
}

/// The word before the one at `at`, and whether something separates the two.
fn word_before<'a>(v: &View<'a>, at: usize) -> (&'a [u8], bool) {
    let mut end = at;
    while at - end < MAX_BEFORE && v.before(end).is_some_and(is_joint) {
        end -= 1;
    }
    let mut start = end;
    while end - start < MAX_BEFORE {
        // The capital before small letters is the first letter of the word.
        if start < end
            && v.buf[start].is_ascii_uppercase()
            && v.buf.get(start + 1).is_some_and(u8::is_ascii_lowercase)
        {
            break;
        }
        match v.before(start) {
            Some(b) if b.is_ascii_alphanumeric() => start -= 1,
            _ => break,
        }
    }
    let camel =
        v.buf[at].is_ascii_uppercase() && v.before(at).is_some_and(|b| b.is_ascii_lowercase());
    (&v.buf[start..end], end < at || camel)
}

/// `pass` alone is a password only as a part of a longer name, such as `DB_PASS`, or in a flag.
fn is_password_part(v: &View, at: usize) -> bool {
    let (before, separate) = word_before(v, at);
    if before.is_empty() {
        return v.before(at) == Some(b'-');
    }
    separate && before.iter().any(u8::is_ascii_alphabetic) && !listed(BEFORE_PASS, before)
}

/// The end of the lexicon word at `at`.
fn lexicon_end(v: &View, at: usize, anchor: Anchor) -> Result<Option<usize>, NeedMore> {
    Ok(match anchor {
        Anchor::Pass => {
            let rest = skip_join(v, at + 4)?;
            let words: &[&[u8]] = match v.at(rest)? {
                Some(b'w' | b'W') => &[b"word", b"wd"],
                Some(b'p' | b'P') => &[b"phrase"],
                _ => &[],
            };
            for word in words {
                if v.literal(rest, word)? {
                    return Ok(Some(rest + word.len()));
                }
            }
            (is_word_end(v, at + 4)? && is_password_part(v, at)).then_some(at + 4)
        }
        Anchor::Pwd => Some(at + 3),
        Anchor::Token => Some(at + 5),
        Anchor::Secret => Some(word_after(v, at + 6, b"key")?.unwrap_or(at + 6)),
        Anchor::Api => match word_after(v, at + 3, b"key")? {
            Some(end) => Some(end),
            None => match word_after(v, at + 3, b"subscription")? {
                Some(end) => word_after(v, end, b"key")?,
                None => None,
            },
        },
        Anchor::KeyOf(len) => word_after(v, at + usize::from(len), b"key")?,
        Anchor::Credential => Some(at + 10),
        _ => None,
    })
}

/// The end of the name that contains the lexicon word at `at`, if the name is secret.
///
/// Letters directly before the word do not matter, so `dbpassword` is secret too.
pub fn secret_name_end(v: &View, at: usize, anchor: Anchor) -> Result<Option<usize>, NeedMore> {
    let Some(mut word) = lexicon_end(v, at, anchor)? else {
        return Ok(None);
    };
    // The usual case, and with the next one the constant-time exit for `tokenizer` (RED-13).
    if !v.at(word)?.is_some_and(|b| is(b, KEY)) {
        return Ok(Some(word));
    }
    if !is_word_end(v, word)? {
        let plural = matches!(v.at(word)?, Some(b's' | b'S')) && is_word_end(v, word + 1)?;
        if plural {
            // `max_tokens` counts the units of a language model. `access_tokens` holds secrets.
            if anchor == Anchor::Token && !listed(TOKEN_KINDS, word_before(v, at).0) {
                return Ok(None);
            }
            word += 1;
        } else {
            let mut end = None;
            for tail in TAILS {
                if v.literal(word, tail)? && is_word_end(v, word + tail.len())? {
                    end = Some(word + tail.len());
                    break;
                }
            }
            let Some(end) = end else {
                return Ok(None);
            };
            word = end;
        }
    }
    let Some((end, last)) = last_word(v, word)? else {
        return Ok(None);
    };
    let describes = !last.is_empty()
        && (listed(DESCRIBING, last)
            // These have recognizers of their own, which take the whole line.
            || listed("authorization cookie", last)
            || anchor == Anchor::Token && listed(DESCRIBING_TOKENS, last)
            || anchor == Anchor::Pass && listed(AFTER_PASS, last)
            || v.buf[..end].ends_with(last)
                && v.buf[..end - last.len()].ends_with(b".")
                && listed(EXTENSIONS, last)
            // `PasswordHasher::new` is a path in code.
            || v.literal(end, b"::")?);
    Ok((!describes).then_some(end))
}

/// The end of the name that goes on at `from`, and its last word without digits. `None` for a
/// run too long to be a name.
fn last_word<'a>(v: &View<'a>, from: usize) -> Result<Option<(usize, &'a [u8])>, NeedMore> {
    let mut last = from..from;
    let mut i = from;
    while let Some(b) = v.at(i)?.filter(|b| is(*b, KEY)) {
        if i - from >= MAX_REST {
            return Ok(None);
        }
        if b.is_ascii_alphabetic() {
            let previous = v.buf[i - 1];
            if i == from || !previous.is_ascii_alphabetic() || starts_word(previous, b) {
                last.start = i;
            } else if b.is_ascii_lowercase() && previous.is_ascii_uppercase() && i - 1 > last.start
            {
                // `URLPath`: the last capital belongs to the next word.
                last.start = i - 1;
            }
            last.end = i + 1;
        }
        i += 1;
    }
    Ok(Some((i, &v.buf[last])))
}

fn starts_word(previous: u8, b: u8) -> bool {
    b.is_ascii_uppercase() && previous.is_ascii_lowercase()
}

/// The class of a whole name, such as a decoded JSON key. Spaces also separate its words.
pub fn classify(name: &[u8]) -> Option<SecretClass> {
    let name = if name.contains(&b' ') {
        let joined = name.iter().map(|b| if *b == b' ' { b'_' } else { *b });
        Cow::Owned(joined.collect::<Vec<u8>>())
    } else {
        Cow::Borrowed(name)
    };
    let end = name
        .iter()
        .rposition(|b| !is_joint(*b))
        .map_or(0, |i| i + 1);
    let ends_with = |word: &[u8]| {
        end.checked_sub(word.len())
            .is_some_and(|start| name[start..end].eq_ignore_ascii_case(word))
    };
    if ends_with(b"authorization") {
        return Some(SecretClass::Auth);
    }
    if ends_with(b"cookie") {
        return Some(SecretClass::Cookie);
    }
    let v = View {
        buf: &name,
        at_end: true,
        floor: 0,
    };
    (0..name.len())
        .any(|at| {
            lexicon_word(&name[at..])
                .is_some_and(|anchor| matches!(secret_name_end(&v, at, anchor), Ok(Some(_))))
        })
        .then_some(SecretClass::Kv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p2_m16_secret_words_are_found_anywhere_in_a_name() {
        for name in [
            "password",
            "DB_PASSWORD",
            "dbpassword",
            "AWS_SECRET_ACCESS_KEY",
            "x-api-key",
            "Api Key",
            "api-subscription-key",
            "clientSecret",
            "password_hash",
            "passwordHash",
            "tokenvalue",
            "token_b64",
            "credentials",
            // The examples of the audit.
            "SECRET_KEY_BASE",
            "DB_PASSWORD_PROD",
            "DB_PASS",
            "PASSWORD1",
            "AccountKey",
            "encryption_key",
            "passwords",
            "api_keys",
            // More of the same kinds.
            "secretKeyBase",
            "db.password.prod",
            "dbPasswordProd",
            "DBPASSWORDProd",
            "DBPassword2",
            "GITHUB_TOKEN_CI",
            "MYSQL_PASS_PROD",
            "smtpPass",
            "--pass",
            "storage_account_key",
            "ENCRYPTION_KEYS",
            "access_tokens",
            "refreshTokens",
            "privateKeys",
            "SECRETS",
            "password__",
        ] {
            assert_eq!(classify(name.as_bytes()), Some(SecretClass::Kv), "{name}");
        }
        for name in ["Set-Cookie", "cookie", "token_cookie"] {
            assert_eq!(classify(name.as_bytes()), Some(SecretClass::Cookie));
        }
        for name in [
            "Proxy-Authorization",
            "authorization",
            "token_authorization",
        ] {
            assert_eq!(classify(name.as_bytes()), Some(SecretClass::Auth));
        }
    }

    #[test]
    fn p2_m16_names_that_only_look_secret_are_not() {
        for name in [
            "max_tokens",
            "total_tokens",
            "tokens",
            "tokens_per_second",
            "tokenizer",
            "token_count",
            "token_logprobs",
            "token_type_ids",
            "tokenBudget",
            "first_token_ms",
            "secret_name",
            "secretary",
            "password_reset_url",
            "passwordless",
            "api_key_env",
            "AWS_ACCESS_KEY_ID",
            "privateKeyPath",
            "password-stdin",
            "pass",
            "passed",
            "PASS",
            "bypass",
            "pass_rate",
            "first_pass",
            "forward_pass",
            "forwardPass",
            "2_pass",
            "compass",
            "low_pass_filter",
            "access",
            "private",
            "primary_key",
            "foreign_key",
            "customer_key",
            "account_id",
            "accounts",
            "keyboard",
            "monkey",
            "key",
            "",
            "hash",
            "token.rs",
            "authorization_code",
            "cookies",
        ] {
            assert_eq!(classify(name.as_bytes()), None, "{name}");
        }
    }
}
