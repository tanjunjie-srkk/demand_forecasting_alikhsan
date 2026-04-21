# Repository skills

This folder contains custom Copilot skills for this repository.

## Structure

Each skill should be in its own folder and must include an `SKILL.md` file:

.github/skills/
  <skill-name>/
    SKILL.md

## How to add a new skill

1. Create a folder for the skill.
2. Add `SKILL.md` with frontmatter:
   - `name`
   - `description`
3. Add clear sections:
   - When to use this skill
   - Repository context
   - Instructions
   - Example prompts

## How to use

In Copilot Chat, invoke the skill by referencing it in your request, for example:
- Use the demand-forecast-assistant skill to review leakage risks in Stage 4.
