# Classmate trial (realistic-scenario validation)

Goal: see how the system works for real students with their own questions, not just my benchmark.

## How to run it

1. Send 3 to 5 classmates the demo link (or run it on your laptop with `docker compose up`).
2. Ask each of them to ask **2 or 3 questions of their own** about ML topics from our course
   (for example something they are studying for another project).
3. Let them open the "Agent steps" block at least once.
4. Then ask them to rate the five statements below from 1 (disagree) to 5 (agree),
   and write one comment. A Google Form works well; copy the answers into `user_trial.csv`.

## Statements (columns in `user_trial.csv`)

| Column | Statement |
|---|---|
| `useful` | The answer was useful for my question |
| `trust` | I trusted the answer more because of the citations and checks |
| `trace` | The agent steps helped me understand how the answer was made |
| `speed` | The waiting time was acceptable |
| `again` | I would use this tool again for course work |

Also fill `participant` (P1, P2, ... no real names), `questions_asked` (how many) and `comment`.

## After the trial

Rebuild the report and slides: the averages and comments are added automatically to the
Results section.
