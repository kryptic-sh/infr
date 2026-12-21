use super::*;

/// Every parameter resolves to a value of its type in its declared range on every fixture, and
/// its setter and getter agree (a parameter wired to the wrong field fails here).
#[test]
fn every_parameter_is_in_range_and_round_trips() {
    let mut keys: Vec<String> = PARAMS.iter().map(|p| p.key()).collect();
    let n = keys.len();
    keys.sort_unstable();
    keys.dedup();
    assert_eq!(n, keys.len(), "duplicate parameter keys");
    for (id, facts) in fixtures() {
        let r = resolve_with(&facts, &Config::default(), table::builtin(), None).unwrap();
        let mut i = 0;
        for p in PARAMS {
            for slot in families::slots(p) {
                let got = (p.get)(&r.tuning, slot);
                assert!(
                    p.ty.admits(&got),
                    "{id}: `{}` = {got} out of range",
                    p.key()
                );
                assert_eq!(
                    r.report.params[i].value,
                    got.to_string(),
                    "{id}: {}",
                    p.key()
                );
                // Write a different in-range value and read it back.
                if p.kind != Kind::Fixed {
                    let other = match (&got, p.ty) {
                        (Value::Bool(b), _) => Value::Bool(!b),
                        (Value::Uint(v), families::Ty::Set(s)) => {
                            Value::Uint(*s.iter().find(|&&x| x != *v).unwrap_or(v))
                        }
                        (Value::Uint(v), families::Ty::Uint { min, max }) => {
                            Value::Uint(if *v < max { v + 1 } else { min })
                        }
                        (Value::Text(t), families::Ty::Choice(words)) => Value::Text(
                            words
                                .iter()
                                .find(|w| **w != t.as_str())
                                .expect("a choice has more than one word")
                                .to_string(),
                        ),
                        (Value::Text(t), families::Ty::Schedule(_)) => {
                            // `auto` and the fixed values are always valid alternatives.
                            Value::Text(if t == "auto" {
                                "1".to_string()
                            } else {
                                "auto".to_string()
                            })
                        }
                        (Value::Text(_), _) => Value::Text("other".to_string()),
                        _ => unreachable!(),
                    };
                    let mut t = r.tuning.clone();
                    (p.set)(&mut t, slot, &other);
                    assert_eq!(
                        (p.get)(&t, slot),
                        other,
                        "{id}: `{}` setter/getter",
                        p.key()
                    );
                }
                i += 1;
            }
        }
        assert_eq!(i, r.report.params.len());
    }
}
