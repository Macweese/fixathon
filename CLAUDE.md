# Project notes for AI agents

This is a 24-hour hackathon project by three first-year computer science students.
We build a tool that ranks data center sites for a compute job by price, carbon and hardware wear.

- The plan, the task list and the shared data formats are in `docs/PLAN.md`. Read it before you do anything.
- How the team uses Git is in `docs/SETUP.md`. How the AI agents work together is in `docs/AI_AGENTS.md`.

## Rules

1. Do not invent data. If you cannot get something, say so. Mock data always has `is_mock = True` and is never shown as real.
2. Say what you checked and what you did not check.
3. Use the shared formats in `docs/PLAN.md` exactly. Other people build against them.
4. One task = one branch = one pull request. Never commit to `main`. Never merge a pull request: a person does that.
5. Never commit API keys, the `data/` folder or the `.venv/` folder. Keys come from environment variables.
   The only data in Git is the small copy in `saved_data/`. Change it only with `python -m src.save_data`.
6. Change only the files that your task needs.
7. Write code that a first-year student can read and explain: plain functions, clear names, short docstrings. Keep it efficient: use vectorised pandas, and save each network response to `data/cache/` so that nothing is fetched twice.
8. Write for people in simple, clear English: short sentences, one idea in each sentence.
