#ifndef POISSON_ROUGE_TOKENIZER_H
#define POISSON_ROUGE_TOKENIZER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct PrTokenizer PrTokenizer;

PrTokenizer *pr_tok_load(const char *tekken_json_path);
void         pr_tok_destroy(PrTokenizer *tok);

uint32_t     pr_tok_vocab_size(const PrTokenizer *tok);
uint32_t     pr_tok_bos_id(const PrTokenizer *tok);
uint32_t     pr_tok_eos_id(const PrTokenizer *tok);
int32_t      pr_tok_special_id(const PrTokenizer *tok, const char *name);

/* Encode UTF-8 text into Tekken n4-v6 token IDs. Returns token count (or -1 on error). */
int64_t pr_tok_encode(
    const PrTokenizer *tok,
    const char        *text,
    size_t             text_len,
    bool               add_bos,
    bool               add_eos,
    uint32_t          *out_ids,
    size_t             max_ids
);

/* Decode token IDs into UTF-8 buffer (null-terminated). Returns bytes written (excl. NUL). */
size_t pr_tok_decode(
    const PrTokenizer *tok,
    const uint32_t    *ids,
    size_t             count,
    bool               skip_special,
    char              *out_buf,
    size_t             max_len
);

/* Format a single user turn `[INST] prompt [/INST]` with optional `[SYSTEM_PROMPT]` and
 * optional `[MODEL_SETTINGS]{"reasoning_effort": "low"|"high"|"max"}[/MODEL_SETTINGS]`. */
int64_t pr_tok_encode_chat_turn_ex(
    const PrTokenizer *tok,
    const char        *system_prompt,    /* may be NULL */
    const char        *reasoning_effort, /* may be NULL; valid: "low", "high", "max" */
    const char        *user_prompt,
    uint32_t          *out_ids,
    size_t             max_ids
);

/* Do the last tokens repeat the same passage, at least three times in a row and over at least 384 tokens?
 * Returns the length of the passage (at most 2048), or 0. The first and last copy may be incomplete. */
uint32_t pr_tok_repeat_period(const uint32_t *ids, uint32_t n);

#endif /* POISSON_ROUGE_TOKENIZER_H */
