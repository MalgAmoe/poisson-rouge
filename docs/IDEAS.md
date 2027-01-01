# Ideas: Super Tools and Scratch Memory

Paused on 2027-01-01. Nothing here is decided or built. Test first, then decide together how the app should work.

## The idea

Today Nano does the work and the app shows it. It could be the other way round: the app prepares knowledge all the time, and Nano is asked only when something needs thinking. Space is traded for speed.

Why, measured on the 32 GB M5:

- Nano writes about 15 tokens per second and reads about 350 per second.
- Loading a saved state takes about 0.02 s; searching 20 files takes about 0.01 s.
- A question costs 2–4 rounds of thinking, searching and reading. The tools themselves take almost no time.

## Three layers of stored knowledge

| Layer | What is stored | Made by | Space |
| --- | --- | --- | --- |
| Index | passages, words, headings, links, meaning | code and a small model | a few KB per passage (estimate) |
| Scratch memory | one page per topic: original passages and Nano's conclusions | code collects, Nano adds | text |
| Saved states | Nano having read that page | Nano, once | 30 MB + about 10 MB per 1,000 tokens |

- Whatever is derived from files can be deleted and rebuilt. Only Nano's conclusions and the user's notes are precious.
- Each passage remembers which version of the file it came from, so an outdated page is noticed.
- Only one saved state can be loaded at a time. Two topics together need a new page that Nano reads once.

## Super tools

Tools that do more work before Nano gets involved: plain code, a small model, or both. Preferably no LLM, each with one narrow job, possibly on the Neural Engine:

- **Meaning**: find passages that say the same in other words; related notes; topics.
- **Relevance**: pick the 5 passages that answer the question out of 50.
- **Reading images**: make the text in scans and screenshots searchable.
- **Not found** (code only): tell Nano that a word is in no file, so it stops looking.
- **Collect everything** (code only): all passages on a topic, file by file, with a clear end.

Nano could also prepare topic pages while the Mac is idle.

## What was tested

20 Markdown files (152 KB), 12 fact questions, each asked once per version. The same setup can differ by about 12% between runs.

| Test | Right | Typical question | Note |
| --- | --- | --- | --- |
| Librarian: ask each saved page separately | 10/12 | 40 s | dropped |
| One big page with all files, thinking limited to 200 tokens, short answers | 11/12 | 14 s | 40,000 tokens, read once in 109 s, 443 MB |
| Nano with its tools, old search | 12/12 | 70 s | "list all machines" took 17 minutes |
| Nano with its tools, new search (in the app since `081bb2d`) | 12/12 | 55 s | same number of lookups |

Without "list all machines", run on the same day:

| Test | Right | Typical question | Total |
| --- | --- | --- | --- |
| Today's app | 11/11 | 52 s | 686 s |
| At most 128 thinking tokens after a tool result instead of 512 | 11/11 | 48 s | 610 s |
| The app searches with the words of the question and attaches the best passages | 11/11 | 29 s | 578 s |

With passages attached, 7 questions needed no lookup and took 177 s instead of 335 s. When the answer was not in the files, Nano searched longer than before (176 s instead of 112 s).

## Next tests

1. **Meaning model**: about 30 questions worded differently from the notes; word search, meaning search, and both. Check whether the model built into macOS is good enough and runs on the Neural Engine. Doesn't need Nano.
2. **Topic page**: 10 questions in a row on one topic, with a prepared page and with a normal chat.
3. **Collect everything**: "list all machines" from a collected page.
4. **Unattended work**: Nano prepares one topic page, the user judges it.

Open question: all tests so far were fact questions on someone else's documents. Which real work should this be designed around?
