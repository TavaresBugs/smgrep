.PHONY: check fmt fmt-check fmt-docs fmt-docs-check typos deny clippy test svgs svgs-check repo-check skill install-cuda audit

check: fmt-check fmt-docs-check typos deny clippy test svgs-check repo-check

fmt:
	cargo fmt --all

fmt-check:
	cargo fmt --all -- --check

fmt-docs:
	prettier --write "**/*.{md,json,yml,yaml}"

fmt-docs-check:
	prettier --check "**/*.{md,json,yml,yaml}"

typos:
	typos

deny:
	cargo deny check

clippy:
	cargo clippy --workspace --all-targets -- -D warnings

test:
	cargo test --workspace

svgs:
	python3 benchmarks/render_svgs.py
	python3 scripts/render_demos.py

svgs-check: svgs
	git diff --exit-code docs/images/

repo-check:
	python3 -B scripts/check_repo.py

skill:
	python3 scripts/package-skill.py

install-cuda:
	cargo install --locked --path crates/smgrep-cli --features cuda --force

audit:
	cargo audit
