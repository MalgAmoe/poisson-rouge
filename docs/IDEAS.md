# Ideas: Super Tools and Scratch Memory

Nothing here is decided or built. Test first, then decide together how the app should work.

## The idea

- **Super tools**: the app does the heavy work for Nano, with plain code, small models that are not LLMs, or both.
- **Scratch memory**: big pages combined with Nano's memories.

Why, measured on the 32 GB M5:

- Nano writes about 15 tokens per second and reads about 350 per second.
- Loading a saved state takes about 0.02 s; searching 20 files takes about 0.01 s.
- A question costs 2–4 rounds of thinking, searching and reading. The tools themselves take almost no time.

## Suggestions, not agreed

Written by Claude to fill in the idea:

- **Not found**: tell Nano that a word is in no file, so it stops looking.
- **Collect everything**: all passages on a topic, file by file, with a clear end.
- **Reading images**: make the text in scans and screenshots searchable.
- **Topic pages**: one page per topic with the original passages and Nano's conclusions, possibly prepared while the Mac is idle. Each passage remembers which version of the file it came from, so an outdated page is noticed.
- **Saved states**: Nano having read such a page, 30 MB + about 10 MB per 1,000 tokens. Only one can be loaded at a time.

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

## Dropped

- **Librarian**: asking each saved page separately (first row above).
- **Search by meaning**, and small models that pick passages. Tried on 2027-01-02 with 30 questions worded differently from the text, right passage in the top 5: words 6, the model built into macOS 3, a small downloaded model (bge-small) 16.
