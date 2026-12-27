#ifndef POISSON_ROUGE_SERVER_H
#define POISSON_ROUGE_SERVER_H

#include <stdint.h>

#include "model.h"
#include "tokenizer.h"

typedef struct {
    PrModel           *model;
    const PrTokenizer *tokenizer;       /* Optional; enables text append & UTF-8 token decoding */
    const char        *model_dir;       /* Optional; locates vision.bin for native Pixtral vision */
    const char        *sock_path;       /* Non-NULL: AF_UNIX daemon; NULL: NDJSON on stdin/stdout */
    const char        *checkpoint_dir;  /* Optional base dir for named checkpoints ("name" field) */
    uint64_t           seed;
    uint32_t           spec_draft;
    uint32_t           mtp_depth;       /* 0=off, 1..3=native MTP speculative draft depth */
} PrServerConfig;

/* Run the native NDJSON stateful inference server (Unix domain socket or stdio).
 * Returns 0 on clean exit/shutdown, nonzero on startup error. */
int pr_server_run(const PrServerConfig *cfg);

#endif /* POISSON_ROUGE_SERVER_H */
