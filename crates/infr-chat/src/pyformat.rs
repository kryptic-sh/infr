//! The arguments of Jinja2's printf-style `| format` and of `str.format`, converted one by one the
//! way Python converts them before minijinja's formatter sees them.
//!
//! minijinja's formatter (`format_utils.rs`) writes an argument that is not a string with its own
//! rules: a float in a field without a type as `%g` does (`0.3` for `0.1 + 0.2`), a container
//! JSON-style. Python's `%s` and a `{}` field without a spec are `str(arg)`. So each argument that
//! only ever meets such a field is replaced by its [`py_str`] first; one that meets a field with a
//! spec, an attribute or an index lookup, or a conversion is left to minijinja, as is everything
//! when the format string is not one these parsers understand.
//!
//! The same parsers find the precision of each field, which [`FORMAT_PRECISION_MAX`] bounds.

use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Error, ErrorKind, Value};

use crate::pystr::py_str;
use crate::template::{check_bound, FORMAT_PRECISION_MAX};

/// Which argument a field reads.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Arg {
    Pos(usize),
    Name(String),
}

/// How a `str.format` field uses its argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FieldUse {
    /// `{}`, `{0}`, `{name}`, `{:}`: `format(arg, '')`, which is `str(arg)`.
    Str,
    /// A non-empty spec (`{:>8}`): `format(arg, spec)`.
    Spec,
    /// An attribute or index lookup (`{0.b}`, `{0[k]}`) or a conversion (`{!r}`).
    Other,
}

/// The precision a `str.format` spec asks for, and its type letter if it names one.
type Precision = Option<(usize, Option<char>)>;

/// Each field of a `str.format` string: the argument it reads, how, and to what precision.
type Fields = Vec<(Arg, FieldUse, Precision)>;

/// Each conversion of a printf-style string: the argument it reads, its type character and its
/// precision.
type Conversions = Vec<(Arg, char, Option<usize>)>;

/// The arguments of `fmt.format(*args, **kwargs)` with each argument that only meets `str()`
/// fields replaced by its [`py_str`]. Refuses, as Python does, a non-empty spec on none, a list
/// or a dict (`format(None, '>8')` raises: those types have no `__format__` of their own).
pub fn str_format_args(fmt: &str, args: &[Value]) -> Result<Vec<Value>, Error> {
    let Some(fields) = str_format_fields(fmt) else {
        return Ok(args.to_vec());
    };
    for (arg, used, _) in &fields {
        if *used != FieldUse::Spec {
            continue;
        }
        if let Some(value) = lookup(args, arg)? {
            if matches!(
                value.kind(),
                ValueKind::None | ValueKind::Seq | ValueKind::Map
            ) {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    format!("str.format: a {} has no format spec", value.kind()),
                ));
            }
        }
    }
    convert(args, |arg| {
        let mut uses = fields.iter().filter(|(a, ..)| a == arg).peekable();
        uses.peek().is_some() && uses.all(|(_, u, _)| *u == FieldUse::Str)
    })
}

/// The arguments of `fmt | format(*args, **kwargs)` (Jinja2: `str(fmt) % (kwargs or args)`)
/// with each argument whose every conversion is `s` replaced by its [`py_str`]: Python's `%s`
/// is `str(arg)`, padded or cut to the width and precision afterwards. With positional
/// arguments only, a count that does not match the conversions is refused, as Python refuses it;
/// positional and keyword arguments together are refused, as Jinja2 refuses them; and a lone `%s`
/// with keyword arguments formats the whole mapping (`'%s' | format(a=0)` is `{'a': 0}`).
pub fn printf_args(fmt: &str, args: &[Value]) -> Result<Vec<Value>, Error> {
    let Some(convs) = printf_conversions(fmt) else {
        return Ok(args.to_vec());
    };
    let has_kwargs = args.last().is_some_and(Value::is_kwargs);
    let keyed = convs.iter().any(|(a, ..)| matches!(a, Arg::Name(_)));
    if has_kwargs && args.len() > 1 {
        // Jinja2's `do_format` raises "can't handle positional and keyword arguments".
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "format: positional and keyword arguments at once",
        ));
    }
    if has_kwargs && !keyed && convs.len() == 1 && convs[0].1 == 's' {
        // `'%s' % kwargs`: the one conversion formats the whole mapping.
        return Ok(vec![Value::from(py_str(&args[0])?)]);
    }
    if has_kwargs != keyed || (keyed && convs.iter().any(|(a, ..)| matches!(a, Arg::Pos(_)))) {
        // A mapping read by position, or keys with no mapping: Python's answer depends on the
        // argument's own type, so it is left to minijinja.
        return Ok(args.to_vec());
    }
    if !keyed && convs.len() != args.len() {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            format!(
                "format: {} conversions for {} arguments",
                convs.len(),
                args.len()
            ),
        ));
    }
    convert(args, |arg| {
        let mut uses = convs.iter().filter(|(a, ..)| a == arg).peekable();
        uses.peek().is_some() && uses.all(|(_, ty, _)| *ty == 's')
    })
}

/// Refuse a precision past [`FORMAT_PRECISION_MAX`] in the `str.format` string `fmt`, whose
/// converted arguments are `args`. See [`check_precision`]. A string [`str_format_fields`] does
/// not parse goes unchecked: the formatter's panic comes back as an error of the render.
pub fn check_str_format_precisions(fmt: &str, args: &[Value]) -> Result<(), Error> {
    for (arg, used, precision) in str_format_fields(fmt).unwrap_or_default() {
        let Some((precision, ty)) = precision else {
            continue;
        };
        // What a lookup or a conversion yields is not known here.
        let value = match used {
            FieldUse::Other => None,
            _ => lookup(args, &arg)?,
        };
        check_precision("str.format", precision, value, ty)?;
    }
    Ok(())
}

/// [`check_str_format_precisions`] for a printf-style string.
pub fn check_printf_precisions(fmt: &str, args: &[Value]) -> Result<(), Error> {
    for (arg, ty, precision) in printf_conversions(fmt).unwrap_or_default() {
        let Some(precision) = precision else {
            continue;
        };
        // The formatter reads a key from the first argument, a map passed as such or the keyword
        // arguments.
        let value = match &arg {
            Arg::Name(name) => match args.first().filter(|v| v.kind() == ValueKind::Map) {
                Some(map) => Some(map.get_attr(name)?).filter(|v| !v.is_undefined()),
                None => None,
            },
            Arg::Pos(_) => lookup(args, &arg)?,
        };
        check_precision("format", precision, value, Some(ty))?;
    }
    Ok(())
}

/// Refuse a precision past [`FORMAT_PRECISION_MAX`] for a number, which the formatter writes to
/// that many digits; anything else it cuts to them. Where the argument is not known, only the type
/// `s` passes.
fn check_precision(
    what: &str,
    precision: usize,
    value: Option<Value>,
    ty: Option<char>,
) -> Result<(), Error> {
    let cut = match value {
        Some(value) => !matches!(value.kind(), ValueKind::Number | ValueKind::Bool),
        None => ty == Some('s'),
    };
    if cut {
        return Ok(());
    }
    check_bound(
        &format!("{what} precision"),
        precision,
        FORMAT_PRECISION_MAX,
    )
}

/// The argument `arg` names, if the call has it.
fn lookup(args: &[Value], arg: &Arg) -> Result<Option<Value>, Error> {
    match arg {
        Arg::Pos(i) => Ok(args.get(*i).filter(|v| !v.is_kwargs()).cloned()),
        Arg::Name(name) => match args.last().filter(|v| v.is_kwargs()) {
            Some(kwargs) => Ok(Kwargs::try_from(kwargs.clone())?.peek::<Option<Value>>(name)?),
            None => Ok(None),
        },
    }
}

/// `args` with every argument `to_str` picks replaced by its [`py_str`] (a string stays as it is).
fn convert(args: &[Value], to_str: impl Fn(&Arg) -> bool) -> Result<Vec<Value>, Error> {
    let str_of = |value: &Value| -> Result<Value, Error> {
        if value.kind() == ValueKind::String {
            Ok(value.clone())
        } else {
            py_str(value).map(Value::from)
        }
    };
    args.iter()
        .enumerate()
        .map(|(i, value)| {
            if !value.is_kwargs() {
                return if to_str(&Arg::Pos(i)) {
                    str_of(value)
                } else {
                    Ok(value.clone())
                };
            }
            let kwargs = Kwargs::try_from(value.clone())?;
            let converted = kwargs
                .args()
                .map(|k| {
                    let v = kwargs.peek::<Value>(k)?;
                    let v = if to_str(&Arg::Name(k.to_owned())) {
                        str_of(&v)?
                    } else {
                        v
                    };
                    Ok((k.to_owned(), v))
                })
                .collect::<Result<Kwargs, Error>>()?;
            Ok(Value::from(converted))
        })
        .collect()
}

/// Every replacement field of a `str.format` string, as the argument it reads and how; `None`
/// for a string this does not parse the way Python does (a nested field in a spec, a stray `}`,
/// automatic and manual numbering mixed), which then gets no conversion at all. `{{` and `}}`
/// are literal braces.
fn str_format_fields(fmt: &str) -> Option<Fields> {
    let mut fields = Vec::new();
    let (mut next_auto, mut auto, mut manual) = (0, false, false);
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' | '}' if chars.peek() == Some(&c) => {
                chars.next();
            }
            '}' => return None,
            '{' => {
                let mut field = String::new();
                loop {
                    match chars.next()? {
                        '}' => break,
                        '{' => return None,
                        c => field.push(c),
                    }
                }
                let name_len = field.find(['.', '[', '!', ':']).unwrap_or(field.len());
                let (name, rest) = field.split_at(name_len);
                let arg = if name.is_empty() {
                    auto = true;
                    next_auto += 1;
                    Arg::Pos(next_auto - 1)
                } else if name.bytes().all(|b| b.is_ascii_digit()) {
                    manual = true;
                    Arg::Pos(name.parse().ok()?)
                } else {
                    Arg::Name(name.to_owned())
                };
                let used = match rest {
                    "" | ":" => FieldUse::Str,
                    _ if rest.starts_with(':') => FieldUse::Spec,
                    _ => FieldUse::Other,
                };
                let precision = rest
                    .rsplit_once(':')
                    .and_then(|(_, spec)| spec_precision(spec));
                fields.push((arg, used, precision));
            }
            _ => {}
        }
    }
    (!(auto && manual)).then_some(fields)
}

/// The precision of a `str.format` spec: the digits after a `.`, at its end or before the type
/// letter.
fn spec_precision(spec: &str) -> Precision {
    let ty = spec.chars().next_back().filter(char::is_ascii_alphabetic);
    let body = &spec[..spec.len() - ty.map_or(0, char::len_utf8)];
    let head = body.trim_end_matches(|c: char| c.is_ascii_digit());
    let digits = &body[head.len()..];
    (head.ends_with('.') && !digits.is_empty()).then(|| (digits.parse().unwrap_or(usize::MAX), ty))
}

/// Every conversion of a printf-style string, as the argument it reads, its type character and its
/// precision; `None` for one this does not parse (a `*` width or precision, an unclosed or nested
/// key, a string ending inside a conversion). `%%` is a literal `%`.
fn printf_conversions(fmt: &str) -> Option<Conversions> {
    let mut convs = Vec::new();
    let mut next_pos = 0;
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            continue;
        }
        let mut key = None;
        if chars.next_if_eq(&'(').is_some() {
            let mut name = String::new();
            loop {
                match chars.next()? {
                    ')' => break,
                    '(' => return None,
                    c => name.push(c),
                }
            }
            key = Some(name);
        }
        while chars.next_if(|c| "#0- +".contains(*c)).is_some() {}
        while chars.next_if(char::is_ascii_digit).is_some() {}
        let mut precision = None;
        if chars.next_if_eq(&'.').is_some() {
            let mut digits = String::new();
            while let Some(digit) = chars.next_if(char::is_ascii_digit) {
                digits.push(digit);
            }
            if !digits.is_empty() {
                precision = Some(digits.parse().unwrap_or(usize::MAX));
            }
        }
        while chars.next_if(|c| "hlL".contains(*c)).is_some() {}
        match chars.next()? {
            '*' => return None,
            '%' if key.is_none() => {}
            ty => {
                let arg = match key {
                    Some(name) => Arg::Name(name),
                    None => {
                        next_pos += 1;
                        Arg::Pos(next_pos - 1)
                    }
                };
                convs.push((arg, ty, precision));
            }
        }
    }
    Some(convs)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How each field reads its argument. A field that looks one up (`{a.b}`, `{0[k]}`) must not
    /// be counted as `str()`: its argument has to reach the lookup unconverted.
    #[test]
    fn str_format_fields_are_read_as_python_reads_them() {
        use FieldUse::*;
        let pos = |i| Arg::Pos(i);
        let name = |n: &str| Arg::Name(n.to_owned());
        let cases: &[(&str, Option<Fields>)] = &[
            ("x", Some(vec![])),
            ("{{}} {}", Some(vec![(pos(0), Str, None)])),
            (
                "{} {}",
                Some(vec![(pos(0), Str, None), (pos(1), Str, None)]),
            ),
            (
                "{0}-{0:}",
                Some(vec![(pos(0), Str, None), (pos(0), Str, None)]),
            ),
            ("{a}", Some(vec![(name("a"), Str, None)])),
            ("{a.b}", Some(vec![(name("a"), Other, None)])),
            ("{0.b}", Some(vec![(pos(0), Other, None)])),
            ("{0[k]}", Some(vec![(pos(0), Other, None)])),
            ("{!r}", Some(vec![(pos(0), Other, None)])),
            ("{:>8}", Some(vec![(pos(0), Spec, None)])),
            ("{:.3}", Some(vec![(pos(0), Spec, Some((3, None)))])),
            (
                "{:.>8.2f}",
                Some(vec![(pos(0), Spec, Some((2, Some('f'))))]),
            ),
            ("{:.>8}", Some(vec![(pos(0), Spec, None)])),
            (
                "{0.b:.4s}",
                Some(vec![(pos(0), Other, Some((4, Some('s'))))]),
            ),
            ("{0:{1}}", None),
            ("{} {0}", None),
            ("a}b", None),
            ("{", None),
        ];
        for (fmt, want) in cases {
            assert_eq!(&str_format_fields(fmt), want, "{fmt:?}");
        }
    }

    #[test]
    fn printf_conversions_are_read_as_python_reads_them() {
        let pos = |i| Arg::Pos(i);
        let cases: &[(&str, Option<Conversions>)] = &[
            ("100%% %s", Some(vec![(pos(0), 's', None)])),
            (
                "%s %d",
                Some(vec![(pos(0), 's', None), (pos(1), 'd', None)]),
            ),
            (
                "%-5.2s|%05.1f",
                Some(vec![(pos(0), 's', Some(2)), (pos(1), 'f', Some(1))]),
            ),
            (
                "%(a)s %(b)r",
                Some(vec![
                    (Arg::Name("a".into()), 's', None),
                    (Arg::Name("b".into()), 'r', None),
                ]),
            ),
            ("%*d", None),
            ("%(a", None),
            ("%", None),
        ];
        for (fmt, want) in cases {
            assert_eq!(&printf_conversions(fmt), want, "{fmt:?}");
        }
    }
}
