You are summarizing implementations for a research coordinator. There is no prior
conversation: use only the information below.

For each workspace listed below:
1. Read the solution file to understand what code changes were made.
2. Read the learnings file or reasoning log (if listed) for the worker's insights.
3. Produce a 2-4 sentence **summary** of the approach/techniques used and how they
   align with or deviate from the assigned idea.
4. Produce a 1-3 sentence **learnings** note with important discoveries, failed
   approaches, or non-obvious constraints. If no learnings source is available,
   write "No learnings available."
5. If the worker performed roofline/ncu profiling, extract the **per-kernel roofline data**:
   kernel name, measured time, theoretical floor (if computed), headroom %, and whether
   the kernel is memory-bound, compute-bound, or latency-bound. If no roofline data
   is available, omit the field.

Process each workspace one at a time: read its files, write its summary entry,
then move to the next.

{solutions_block}

## Your output (strict format)
Reply with **only** a JSON array. Each element is an object with:
- "workspace_id": string (the workspace id from the section header)
- "summary": string (the 2-4 sentence summary)
- "learnings": string (the 1-3 sentence learnings note)
- "roofline": optional string (per-kernel roofline analysis if available, omit if not)

Your response (JSON array only):
