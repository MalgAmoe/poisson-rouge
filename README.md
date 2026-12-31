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

- An Apple M5 Mac with 32 GB of memory. This is the only machine it has been tuned and measured on.
- macOS 26 and Xcode.
- About 115 GB of free disk space: 59 GB for the original model and 54 GB for the converted one. The engine only needs the converted model and `tekken.json` from the original.
- To get the model: Python 3, [`uv`](https://docs.astral.sh/uv/) and the Hugging Face `hf` command.

## The app

### Run it

From the project folder:

```bash
make app                     # build the app and the engine
./build/poisson_rouge_app    # open the app
```

Notes and files work right away. To chat with Nano, [get the model](#get-the-model) once, then click **Wake Nano** in the app. It starts the engine for you.

### What it does

- Edit and search folders of Markdown notes. They stay plain files on your disk.
- View images, PDFs, tables and code.
- Chat with Nano about your files. It can search, read and edit them, and run commands.
- Put Nano to sleep to free its memory.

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
| Writing a reply | 16–20 tokens per second (with `repack-mtp`) |
| Reading a prompt | 345–397 tokens per second |
| Memory at 128K context | about 16 GB |

## Get the model

Only needed once, and only if you want to use Nano:

```bash
REPACK=0 make fetch-weights    # download
make repack-fp4-trunk          # convert
make repack-mtp                # optional: faster replies
make repack-vision             # optional: lets Nano read images and PDF pages
```

## Development

```bash
make check         # engine tests
./verify_app.sh    # app tests
```

- [SPEC.md](SPEC.md): how the engine and the app work
- [AGENTS.md](AGENTS.md): the rules the code must follow
- [docs/DECISIONS.md](docs/DECISIONS.md): design decisions and why they were made
- [docs/LOG.md](docs/LOG.md): experiments and measurements
