# Project rules

- This project is local-first and private by default. Never add publication, rights, release, Digest, launcher, or `private_use` overlay flows.
- Keep `projects/` strictly for real translation project workspaces (`projects/<id>/` with `project.json`). Store unimported source books under ignored `inputs/`, cross-project defect knowledge under ignored `knowledge/`, local development/audit/smoke artifacts under ignored `.local/`, and automated test scratch directories exclusively under ignored `.test-tmp/`. Never place tests, audits, smoke runs, or Git worktrees inside `projects/`.
- The only initial language pair is `en` → `zh-Hans`; language rules live in its language package, not in the format adapters or shared pipeline.
- EPUB and Markdown adapters produce the same canonical model and use the same translation, glossary, state, and QA code.
- Preserve input files and format structure. Reject encrypted content/DRM; preserve standard font obfuscation without decrypting it.
- Use provider adapters for network calls. Never put API keys in project files or send local files anywhere except the configured provider request.
- Keep changes small and run `python -m unittest discover -s tests -v` after implementation changes.
- Run the 50,100-unit large-book regression only in GitHub Actions after push, never locally. Local test discovery skips it automatically; keep the small long-book smoke test enabled locally.
- After committing and pushing changes that require large-book regression, confirm that GitHub has started the large-book test. Once all other test jobs have completed, you may stop waiting and report the commit, job results, run URL, and the large-book test's current status. Leave the GitHub run active; do not report a running test as passed.

# Host integration

- Drive translation through `private_translate.host`: call `advance_host_run`, dispatch its returned tasks, submit worker JSON with `submit_host_result`, then advance again. Do not wait for a worker inside a Python call.
- Query projects and progress with `list_projects` and `get_project_status`. Create workspaces with `core.project.create_project`, and finish with `core.pipeline.build_project` and `validate_project`; the package has no product CLI entry point.
- Dispatch translation and chapter review to distinct real host workers. Bind each task's logical `worker_id` to its actual worker; workers write only their result JSON under the ignored project, and the core applies results.
- Dispatch terminology proposals and book-consistency review through the same host handoff. Keep terminology approval manual; bind consistency review to an independent reviewer and its fixes to the original translation owner. Pass explicit `ModelRouting` (or `ProviderCapabilities`) task budgets to `advance_host_run`; the formal host path does not create or call an HTTP provider.
- Use tiered `ModelRouting` (default preset `ModelRouting.balanced`: `fast` for `terminology` and `book_consistency`, `standard`/`strong` for `translation`, `strong` for `chapter_review`, `repair`, and `spotcheck`; or `ModelRouting.economy` to also route `translation` to `fast`). Each dispatched task carries concrete `model` and `tier` (`fast` / `standard` / `strong`). The core has no hardcoded fallback model; dispatch to a matching available host worker and surface unavailable selections instead of silently substituting a model or API backend.
- Run the two tasks from `start_host_spotcheck` on two distinct workers, submit both results, and call `finish_host_spotcheck`. When `model=` is omitted, `start_host_spotcheck` inherits the project's saved `routing.spotcheck` slot. Follow existing defect closure rules when findings exist; two consecutive passing rounds with different seeds are required before `build_project` and `validate_project`.
- On a later turn or a new Python process, read `get_host_request` and resume the existing task IDs. Keep routing/capabilities/reviewer settings stable while a request is pending, and serialize core writes for one project.
