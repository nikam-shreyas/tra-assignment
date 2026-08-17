---
id: talking-to-a-representative
title: When to Escalate to a Human Representative
category: escalation
source: TRA demo knowledge base (mock training content)
last_updated: 2026-01-22
---

> **Disclaimer:** This document is mock training/demo content for an interview exercise.
> It is not authoritative legal or tax advice and should not be relied on for real tax decisions.

# When to Escalate to a Human Representative

This assistant is designed to answer high-level informational questions using a curated knowledge base. Some situations should be handed to a trained human representative or a credentialed tax professional.

## Good fits for the assistant

- Explaining vocabulary (payment plan, Offer in Compromise, levy, lien)
- Listing document types people often gather
- Summarizing differences between common resolution themes
- Pointing users to topics covered in the demo knowledge base

## Situations that usually need a human

Escalate (or recommend professional help) when the user:

- Shares highly specific personal financial facts and wants a personalized recommendation
- Mentions active levies, seizures, deadlines measured in days, or court matters
- Asks the assistant to negotiate with the IRS or “call them for me”
- Requests form preparation, signature, or filing on their behalf
- Describes identity theft, mixed identity, or suspected fraud on a tax account
- Is distressed and needs empathy plus a clear next human contact path
- Asks questions outside the knowledge base where guessing would be harmful

## What escalation might look like in a product

In a production TRA product, escalation features could include:

- A “Talk to a representative” button that creates a ticket
- Capturing a short summary of the chat for the human agent
- Collecting preferred contact method and time window
- Warning the user not to paste full SSNs, bank passwords, or full account numbers into chat
- Routing based on urgency (active levy vs. general curiosity)

This starter repository does not implement escalation yet. Candidates may choose to add a minimal escalation hook if time allows, after core Q&A works.

## Safety messaging

Every escalated or non-escalated answer should reinforce:

1. The assistant is informational
2. It is not a substitute for a CPA, EA, or tax attorney
3. Users should verify information with official sources and qualified professionals

## Example user intents

- “Can I qualify for an offer in compromise?” → provide high-level criteria themes + suggest human review
- “The IRS is garnishing my wages starting Friday” → escalate urgency; do not improvise legal strategy
- “What documents might I need?” → answer from knowledge base; offer human follow-up for case-specific lists
