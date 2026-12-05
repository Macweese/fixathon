# Project notes for AI agents

This is a 24-hour hackathon project by three first-year computer science students.
We build a router that sends flexible compute jobs to idle GPUs. It picks the place and the hour where the sum of electricity, carbon and hardware wear is lowest.
We submit to Track 2A (ABB, Reinvent Industrial Processes).

- The design is in `docs/DESIGN.md`. It is the source of truth. Read it before you do anything.
- The shared data formats and function signatures are in `src/contracts.py` (part 2). `docs/PIVOT.md` says which files stay, which are rewritten and which are deleted.
- `docs/PLAN.md` is the plan of the first design (a ranker for five sites, Track 3). It is history. Where it disagrees with `docs/DESIGN.md`, the design wins.
- How the team uses Git is in `docs/SETUP.md`. How the AI agents work together is in `docs/AI_AGENTS.md`.

## Rules

1. Do not invent data. If you cannot get something, say so. Mock data always has `is_mock = True` and is never shown as real.
2. Say what you checked and what you did not check.
3. Use the shared formats in `src/contracts.py` exactly. Other people build against them.
4. One task = one branch = one pull request. Never commit to `main`. Never merge a pull request: a person does that.
5. Never commit API keys, the `data/` folder or the `.venv/` folder. Keys come from environment variables.
   The only data in Git is the small copy in `saved_data/`. Change it only with `python -m src.save_data`.
6. Change only the files that your task needs.
7. Write code that a first-year student can read and explain: plain functions, clear names, short docstrings. Keep it efficient: use vectorised pandas, and save each network response to `data/cache/` so that nothing is fetched twice.
8. Write for people in simple, clear English: short sentences, one idea in each sentence.
