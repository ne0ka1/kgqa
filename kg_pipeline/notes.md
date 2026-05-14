# Note

That’s a very solid diagnosis. Your three buckets are exactly the right abstraction.

- **1) word -> entity/relation grounding**  
  Your Beatles example is classic lexical fragility: “genre” alone is too weak, “music genre” aligns better with KG relation wording. This is usually the biggest early bottleneck.

- **2) sentence -> compositional decomposition**  
  Also correct. Even with perfect grounding, LLM can miss operator structure (`and`, path depth, nested constraints). This is where schema constraints and post-parse checks matter most.

- **3) ambiguity / coordination (“or”, scope, intent)**  
  Definitely. “or” is especially tricky because user intent may be inclusive union, alternative constraints, or colloquial phrasing. These are semantic ambiguities, not just parsing bugs.

If you keep these as your evaluation axes, you’ll make progress faster than “overall accuracy” debugging. A practical framing is:

- **Grounding quality** (candidate recall/precision)
- **Logical form correctness** (operator/direction/path structure)
- **Semantic disambiguation** (user intent under ambiguity)

Your “genre vs music genre” result is strong evidence that improving bucket (1) (likely hybrid lexical+embedding + synonym expansion) will give immediate gains.

ah data-completeness is not our concern. we already pat3ched the relation direction thing. for question outside our dsl, the answer is usually 0. I think what I provided is core 3 problems.

(Schema/operator coverage gap
user asks things outside your DSL (count, superlative, time filters, comparison, aggregation).
system returns valid JSON but semantically under-specifies the question.)

Guess the LLM should first rewrite the question so that it is more KG-friendly.

## Note 1

- What are the main actors for the movie million dollar baby?
- who are artists in zeppelin?

"What are some other movies that the leading actors for the movie million dollar baby also starred in?"

This is actually a useful project finding, not bad news. It shows your parser already works on the easy fragment and breaks on a harder class: nested referential questions with hidden intermediate variables. That gives you a very natural next-step story for your supervisor: the main bottleneck is not execution, but decomposition and relation disambiguation for compositional questions.

Detect whether the question is single-hop or compositional.
If compositional, rewrite it into explicit subquestions.
Parse each subquestion separately.
Compose the final JSON AST.

## Note 2

"What music genre is Beatles?" produced 7 answers. (Rock, Pop, British Rock, etc.)
but: "What genre is Beatles?" produced 0 answers. This is brittle.

# Embedding

Yes — for natural language input, embeddings are usually better for recall than pure lexical matching.

Practical view:

Lexical (current): fast, simple, transparent, great when entity strings appear in question.
Embedding retrieval: better when wording is paraphrased (“who acted in” vs actorstarredinmovie), but heavier and can introduce semantic false positives.

Best pattern here is hybrid, not replace:

Keep lexical scorer (precision + exact grounding).
Add embedding retrieval for recall.
Merge/rerank candidates (e.g., weighted sum).
Still constrain LLM to top-k merged candidates.
For this repo, I’d recommend:

start with lexical+embedding for entities only first (relations later),
use a local sentence-embedding model,
cache KG label embeddings once to disk.
So: embedding is better for NL robustness, but hybrid lexical + embedding is usually the sweet spot for KG grounding pipelines like yours.

# Complex query

That failure makes sense. Your prototype is probably fine; the hard part is that the second question is **not a flat entity-relation query** but a **compositional, nested query with an implicit reference step**, so direct one-shot translation is much more brittle. [aclanthology](https://aclanthology.org/2025.findings-acl.1387.pdf)

## Why it fails

“The actors of *Million Dollar Baby*” is basically a simple anchored relation lookup: start from one entity and traverse one relation. But “other movies that the leading star of *Million Dollar Baby* participates in” requires at least three extra decisions: identify what “leading star” means, resolve it to one actor, then use that actor as an intermediate variable to retrieve movies while excluding the original movie. That kind of sequential plus compositional reasoning is exactly where decomposition methods help most. [aclanthology](https://aclanthology.org/2025.findings-acl.272.pdf)

In rough logic, the second question is closer to:

\[
\exists a \; \big( lead\_actor(MillionDollarBaby, a) \wedge acts\_in(a, m) \wedge m \neq MillionDollarBaby \big)
\]

or, if your KG does not have a `lead_actor` relation, it becomes ambiguous and may need approximation through `starring` or `cast`. [sites.computer](http://sites.computer.org/debull/A22dec/p3.pdf)

## What this tells you

This is actually a **useful project finding**, not bad news. It shows your parser already works on the easy fragment and breaks on a harder class: **nested referential questions with hidden intermediate variables**. That gives you a very natural next-step story for your supervisor: the main bottleneck is not execution, but decomposition and relation disambiguation for compositional questions. [arxiv](https://arxiv.org/html/2305.01157v3)

## Best practical fix

The simplest improvement is: **don’t ask the LLM to emit the final AST in one step for these questions**. Instead, add a lightweight intermediate stage: [aclanthology](https://aclanthology.org/2025.findings-acl.272.pdf)

- Detect whether the question is **single-hop** or **compositional**.
- If compositional, rewrite it into explicit subquestions.
- Parse each subquestion separately.
- Compose the final JSON AST.

For your example:

1. “Who is the leading star of *Million Dollar Baby*?”
2. “What movies does that actor participate in?”
3. “Exclude *Million Dollar Baby*.”

That is very close to the chain decomposition idea used in LARK, where multi-operation queries are deterministically broken into elementary queries before reasoning. [arxiv](https://arxiv.org/html/2305.01157v3)

## What to change in your system

Your current schema is already decent, but your parser likely needs one more layer of control:

- **Add a query-type classifier**: simple path vs compositional query. [aclanthology](https://aclanthology.org/2025.findings-acl.1387.pdf)
- **Add explicit variable slots**: your JSON currently has nodes and operators, but for nested questions it may help to represent intermediate bindings more explicitly, even if only internally. [sites.computer](http://sites.computer.org/debull/A22dec/p3.pdf)
- **Add paraphrase rewriting**: rewrite “the leading star of X” into a canonical pattern like “the actor who stars in X” before parsing. [aclanthology](https://aclanthology.org/2025.findings-acl.272.pdf)
- **Use candidate relations more aggressively**: if the KG lacks `lead_actor`, the model should fall back to the closest available supported relation instead of inventing semantics. [proceedings.mlr](https://proceedings.mlr.press/v162/zhu22c/zhu22c.pdf)

## What to tell your supervisor

A good way to phrase it is:

- “The prototype works on simple anchored queries.”
- “The current failure mode is compositional questions with implicit intermediate entities.”
- “So the next step is to add query decomposition or rewriting before final JSON generation.”
- “This is consistent with prior work showing that complex KG queries benefit from decomposition into smaller reasoning steps.” [aclanthology](https://aclanthology.org/2025.findings-acl.1387.pdf)

That sounds like progress, because it is progress.

## My recommendation

For your course project, I would **not** try to solve full natural language complexity. Just support a restricted but clean subset:

- single anchored path queries,
- conjunctions,
- simple exclusions,
- and maybe one compositional template like “other X that Y of Z is related to.”

If you make that one hard pattern work through decomposition, that is already a very nice result for an independent study. [proceedings.mlr](https://proceedings.mlr.press/v162/zhu22c/zhu22c.pdf)