# Human evaluation protocol

No human ratings have been collected yet. This file explains how to collect them.

## Material

- `results/human_evaluation/rating_form.csv`: 44 messages, each with four bouquets labeled A to D.
- `results/human_evaluation/answer_key_do_not_share.csv`: which method produced each letter. Keep this file away from raters.

The four bouquets per message come from: random selection, the rule-based baseline, the hybrid ranking with even stem counts, and the hybrid ranking with CP-SAT optimization. The letter order is shuffled per message with a fixed seed.

## Raters

- At least 5 raters, so you measure agreement between raters.
- Include at least 1 florist if possible. Florists bring trained judgment on aesthetic compatibility.
- Raters should not know which method produced which bouquet.

## Instructions for raters

For each message, read the message first, then rate each bouquet from 1 (poor) to 5 (excellent) on four criteria:

1. Emotional appropriateness: does this bouquet fit the feeling and purpose of the message?
2. Aesthetic compatibility: would these flowers and colors look good together in one bouquet?
3. Message clarity: would a recipient who knows common flower meanings understand what the sender wants to say?
4. Personal preference: would you send this bouquet for this message?

Add a comment when a flower in a bouquet feels wrong for the message.

## Analysis

1. Join the filled forms with the answer key on `scenario_id` and `option`.
2. Report the mean and standard deviation per method and criterion.
3. Measure inter-rater agreement with Krippendorff's alpha (ordinal).
4. Compare methods with a Friedman test across messages, then paired Wilcoxon tests with Holm correction.
5. Report results next to the automatic proxy metrics in `results/bouquet_evaluation_summary.csv`, and never mix the two.
