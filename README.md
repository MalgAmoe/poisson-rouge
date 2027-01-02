<p align="center">
  <img src="assets/logo.png" alt="Poisson Rouge" width="220">
</p>

# Poisson Rouge

Poisson Rouge is two things:

- **An engine** that runs [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), a 95B model, entirely on a 32 GB Apple M5 Mac.
- **A Mac app** for working with your notes and files, with Nano's help when you want it.

The engine also runs on its own, so other programs can use it. The app also works without the model.

Both are written in C and Objective-C with Metal, with no third-party libraries.

## Requirements

- An Apple M5 Mac with 32 GB of memory. This is the only machine it has been tuned and measured on. It doesn't use the extra memory of a bigger Mac yet: the app keeps at most about 14 GB of the model's experts in memory.
- macOS 26 and Xcode, with its Metal compiler: `xcodebuild -downloadComponent MetalToolchain`.
- About 115 GB of free disk space: 59 GB for the original model and 54 GB for the converted one. The engine only needs the converted model and `tekken.json` from the original.
- To get the model: Python 3 (comes with Xcode) and [`uv`](https://docs.astral.sh/uv/).

## The app

### Run it

From the project folder:

```bash
make app                     # build the app and the engine
./build/poisson_rouge_app    # open the app
```

Notes and files work right away. To chat with Nano, [get the model](#get-the-model) once, then click **Wake Nano** in the app. It starts the engine for you.

Options: `--dir PATH` opens a folder, `--read-only` starts in Read-Only mode, `--no-tools` starts with Nano's tools off. `--help` lists them all.

### What it does

- Edit and search folders of Markdown notes. They stay plain files on your disk.
- View images, PDFs, tables and code.
- Chat with Nano about your files. It can search, read and edit them, and run commands. You can write to it while it works.
- Nano keeps notes for itself between chats, called *memories*. Each folder has its own, stored outside the folder. Nano sees the list in every chat and loads the ones it needs.
- Put Nano to sleep to free the RAM it uses.

By default Nano can change files, and its shell commands run with your permissions. **Read-Only** mode stops it from changing files.

## The engine

### Run it

The app starts the engine by itself. To use it without the app, [get the model](#get-the-model), then from the project folder:

```bash
make
./build/poisson_rouge --model-dir weights/repacked-fp4-trunk --tekken weights/hf/tekken.json \
    --chunks 48 --max-chunks 56 --serve-sock /tmp/poisson-rouge.sock
```

Wait until it says `Listening`, then chat with it from another terminal:

```bash
python3 tools/pr_client.py --chat
```

Programs talk to it with one JSON message per line, over a Unix socket or standard input and output (`--serve-stdio`). [tools/pr_client.py](tools/pr_client.py) is a small Python client you can start from.

### What it does

- Up to 128K tokens of context.
- Reads images and PDF pages.
- Saves a conversation and restores it later.
- Gives memory back when macOS runs low.

Measured on a 32 GB M5:

| | |
| --- | --- |
| Writing a reply | 15–20 tokens per second (with `repack-mtp`) |
| Reading a prompt | 345–397 tokens per second |
| Memory at 64K context, the default in the app | about 17 GB, and up to 2 GB more when there is room |

### How a 95B model fits in 32 GB

The converted model is about 50 GB, so it can't all be in memory. It doesn't need to be.

**Only the useful part is in memory.** Nano has a core that is used for every token, and 14,336 *experts* of about 3 MB each. Each token uses only 280 of them. The experts stay on the SSD, and the engine keeps the most used ones in memory. When one is missing, it is read from the SSD while the GPU works on something else.

| In memory | Size |
| --- | --- |
| The core, always there | 2.85 GB |
| The most used experts | about 12 GB |
| The layer that guesses the next token (`repack-mtp`) | about 0.6 GB |
| Working space | about 0.5 GB |
| The conversation | up to 1.3 GB, at 128K tokens |

**It makes room for your other apps.** When macOS runs low on memory, the engine frees part of its experts right away, and takes the memory back later. Nano gets slower in the meantime, but keeps working.

**The conversation can be edited.** Finished thinking and old tool results can be cut out without reading everything again.

### How the weights are compressed

Each part is compressed only as far as it can be without hurting the answers much:

| Part | Format | Why |
| --- | --- | --- |
| Experts | 4-bit, exactly as published | Going below 4-bit already hurt quality when tried on two layers |
| Largest parts of the core | 4-bit, with more precise scales | They take the most memory and lose little |
| Output layer, attention and a few others | 8-bit | Attention lost too much at 4-bit |
| The parts that choose experts, and other small parts | 16-bit, as published | They are small, and mistakes there matter most |

This brings the core from 7.85 GB down to 2.85 GB, which leaves more room for experts, so replies are faster. Compared with the original core, the converted model picked the same most likely token in all 67 test positions, and its perplexity went up by 2.3% (lower is better).

The full details and measurements are in [SPEC.md](SPEC.md) and [docs/DECISIONS.md](docs/DECISIONS.md).

## Get the model

Only needed once, and only if you want to use Nano:

```bash
make fetch-weights             # download
make repack-fp4-trunk          # convert
make repack-mtp                # optional: faster replies
make repack-vision             # optional: lets Nano read images and PDF pages
```

To run the model exactly as Mistral published it, without our compression, convert it into its own folder (another 59 GB):

```bash
make repack-native
make repack-mtp OUT=weights/repacked-native       # optional
make repack-vision OUT=weights/repacked-native    # optional
```

Then [start the engine yourself](#run-it-1) with `--model-dir weights/repacked-native`. It needs 5 GB more memory, so on a 32 GB Mac use fewer chunks, for example `--chunks 28 --max-chunks 28`. It writes about 10 tokens per second there, against 17 for the compressed model. The app uses an engine that is already running; otherwise **Wake Nano** starts the compressed model.

## Development

```bash
make check         # engine tests (needs uv)
./verify_app.sh    # app tests
```

- [SPEC.md](SPEC.md): how the engine and the app work
- [AGENTS.md](AGENTS.md): the rules the code must follow
- [docs/DECISIONS.md](docs/DECISIONS.md): design decisions and why they were made
- [docs/LOG.md](docs/LOG.md): experiments and measurements
