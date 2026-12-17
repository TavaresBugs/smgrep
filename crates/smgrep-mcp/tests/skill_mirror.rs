//! Guards against drift between the canonical skill and its single-file mirror.

use std::path::PathBuf;

#[test]
fn single_file_skill_mirror_matches_canonical_skill() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let canonical = std::fs::read_to_string(root.join("skills/smgrep/SKILL.md"))
        .expect("canonical skill must exist");
    let mirror = std::fs::read_to_string(root.join("configs/antigravity.skill.md"))
        .expect("single-file mirror must exist");
    assert_eq!(
        canonical, mirror,
        "configs/antigravity.skill.md must be byte-identical to skills/smgrep/SKILL.md"
    );
}
