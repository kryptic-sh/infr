use super::*;

/// Every `.comp` source has a class, every class entry names a source, and each assignment
/// agrees with what the source uses: class 4 exactly the cooperative-matrix kernels, class 2
/// only kernels with subgroup operations, class 5 none with any.
#[test]
fn every_shader_is_classified() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let mut found: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| {
            let p = e.unwrap().path();
            (p.extension()? == "comp").then(|| p.file_stem()?.to_str().map(str::to_string))?
        })
        .collect();
    found.sort_unstable();
    assert!(
        found.len() > 100,
        "the shader scan found {} files",
        found.len()
    );
    let listed: Vec<&str> = SHADER_CLASSES.iter().map(|(n, _)| *n).collect();
    let missing: Vec<&String> = found
        .iter()
        .filter(|f| !listed.contains(&f.as_str()))
        .collect();
    assert!(
        missing.is_empty(),
        "shaders with no class in tuning/classes.rs: {missing:?}"
    );
    let stale: Vec<&&str> = listed
        .iter()
        .filter(|l| !found.iter().any(|f| f == *l))
        .collect();
    assert!(
        stale.is_empty(),
        "classes.rs names shaders that do not exist: {stale:?}"
    );
    for (name, class) in SHADER_CLASSES {
        let src = std::fs::read_to_string(dir.join(format!("{name}.comp"))).unwrap();
        let code = strip_comments(&src);
        let coopmat = code.contains("coopmat") || code.contains("GL_KHR_cooperative_matrix");
        let subgroup = uses_subgroup_ops(&code);
        match class {
            ShaderClass::C4 => assert!(coopmat, "{name}: class 4 but no cooperative matrix"),
            _ => assert!(
                !coopmat,
                "{name}: uses cooperative matrix but is not class 4"
            ),
        }
        match class {
            ShaderClass::C2 => assert!(subgroup, "{name}: class 2 but no subgroup operation"),
            ShaderClass::C5a | ShaderClass::C5b => {
                assert!(!subgroup, "{name}: class 5 but uses subgroup operations")
            }
            _ => {}
        }
    }
}

fn strip_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix("//") {
            rest = r.find('\n').map_or("", |i| &r[i..]);
        } else if let Some(r) = rest.strip_prefix("/*") {
            rest = r.find("*/").map_or("", |i| &r[i + 2..]);
        } else {
            let c = rest.chars().next().unwrap();
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    out
}

/// A subgroup builtin, a `subgroup*(` operation, or one of `wave64.glsl`'s `w64_*(` wrappers.
fn uses_subgroup_ops(code: &str) -> bool {
    if code.contains("gl_Subgroup") || code.contains("gl_NumSubgroups") {
        return true;
    }
    let call_after = |prefix: &str| {
        code.match_indices(prefix).any(|(i, _)| {
            let before_ok = i == 0
                || !code[..i]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
            let tail = &code[i + prefix.len()..];
            let ident_end = tail
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(tail.len());
            before_ok && ident_end > 0 && tail[ident_end..].trim_start().starts_with('(')
        })
    };
    call_after("subgroup") || call_after("w64_")
}

/// The inventory check is not vacuous: a class-5 assignment for a kernel that uses subgroup
/// operations, and a class-4 assignment for a kernel with no cooperative matrix, are both caught.
#[test]
fn the_inventory_checks_can_fail() {
    let rms = strip_comments(
        &std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/rmsnorm.comp"),
        )
        .unwrap(),
    );
    assert!(uses_subgroup_ops(&rms));
    let add = strip_comments(
        &std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/add.comp"))
            .unwrap(),
    );
    assert!(!uses_subgroup_ops(&add) && !add.contains("coopmat"));
}
