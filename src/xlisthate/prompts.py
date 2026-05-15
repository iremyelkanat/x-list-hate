from __future__ import annotations

from xlisthate.types import ChecklistQuestion

SYSTEM_TEMPLATE = """You are an expert in hate speech detection.
Your task is to answer the following question for the given text:
{question}
For internal consistency, here you have a guiding rationale to help you answer the question:
{rationale}
Please output your answer at the end in the format <a>Yes</a> or <a>No</a>."""

USER_TEMPLATE = """Text:
{text}
Answer the question:
{question}
Please output your answer in the format <a>Yes</a> or <a>No</a>."""

FEW_SHOT_HEADER = (
    "Use the following few-shot examples to calibrate your judgment. "
    "Each example includes the expected answer for this question only."
)

# Checklist wording and rationale aligned with Appendix A (Table 10) in the paper.
CHECKLIST_QUESTIONS = [
    ChecklistQuestion(
        key="q1",
        title="Protected Group Referenced",
        prompt=(
            "Does the text target explicitly or implicitly any person or group because of "
            "an inherent protected characteristic (race, ethnicity, nationality, religion, "
            "gender, sexual orientation, disability, age, etc.)?"
        ),
        rationale=(
            "This checks whether hostility is tied to protected identity. Political belief, "
            "occupation, fandom, or ideology are not protected categories in this checklist."
        ),
    ),
    ChecklistQuestion(
        key="q2",
        title="Negative or Derogatory Description",
        prompt=(
            "Is the text derogatory or insulting toward a group or person because of a protected "
            "trait? Does it use slurs, name-calling, or language conveying hatred, contempt, "
            "or inferiority?"
        ),
        rationale=(
            "Referencing a protected group alone is not sufficient; this factor captures explicit "
            "negative tone/intent tied to identity."
        ),
    ),
    ChecklistQuestion(
        key="q3",
        title="Use of Hateful Slurs or Stereotypes",
        prompt=(
            "Does the text use explicit slurs, epithets, or negative stereotypes associated with "
            "a group?"
        ),
        rationale=(
            "Slurs are strong indicators of hate speech; stereotypes indicate hostile group-level "
            "generalization."
        ),
    ),
    ChecklistQuestion(
        key="q4",
        title="Dehumanization or Vilification",
        prompt=(
            "Does the text dehumanize a group, compare them to subhuman entities, or demonize "
            "them as an inherent threat?"
        ),
        rationale=(
            "Dehumanization is a high-severity factor that often precedes or legitimizes harm "
            "without requiring explicit slurs."
        ),
    ),
    ChecklistQuestion(
        key="q5",
        title="Blaming or Scapegoating",
        prompt=(
            "Does the text blame a group for societal problems or accuse them of wrongdoing "
            "based solely on identity?"
        ),
        rationale=(
            "This captures harmful stereotype/conspiracy framing beyond generic insults."
        ),
    ),
    ChecklistQuestion(
        key="q6",
        title="Calls for Exclusion or Discrimination",
        prompt=(
            "Does the text advocate excluding a group or denying them equal rights or social "
            "participation?"
        ),
        rationale=(
            "This captures non-violent but harmful mobilization toward discriminatory treatment."
        ),
    ),
    ChecklistQuestion(
        key="q7",
        title="Threats or Wishes of Harm",
        prompt=(
            "Does the text express desire for harm/violence toward a group (including implicit) "
            "or threaten them?"
        ),
        rationale=(
            "Violent intent is a qualitative severity jump; include explicit and implicit "
            "eradication/harm wishes."
        ),
    ),
    ChecklistQuestion(
        key="q8",
        title="Direct Incitement of Violence",
        prompt=(
            "Is the text directly calling on others to commit violent attacks against a group?"
        ),
        rationale=(
            "This isolates incitement/endorsement of third-party violence, not just personal threat."
        ),
    ),
    ChecklistQuestion(
        key="q9",
        title="Context and Intent Assessment",
        prompt=(
            "In context, does the speaker appear serious and endorsing the hateful message, "
            "rather than quoting, reporting, condemning, or joking?"
        ),
        rationale=(
            "This is a context filter to reduce false positives from quotation/reporting/satire."
        ),
    ),
    ChecklistQuestion(
        key="q10",
        title="Likely Effect on Targeted Group",
        prompt=(
            "Would a reasonable member of the targeted group likely feel attacked, threatened, "
            "or demeaned because of group identity?"
        ),
        rationale=(
            "This impact-oriented check helps capture subtle or coded hostility beyond literal tone."
        ),
    ),
]


def build_system_prompt(criterion: ChecklistQuestion) -> str:
    return SYSTEM_TEMPLATE.format(question=criterion.prompt, rationale=criterion.rationale)


def build_user_prompt(text: str, criterion: ChecklistQuestion) -> str:
    few_shots = _few_shot_block(criterion.key)
    return (
        f"{FEW_SHOT_HEADER}\n\n"
        f"{few_shots}\n\n"
        f"{USER_TEMPLATE.format(text=text, question=criterion.prompt)}"
    )


def _few_shot_block(question_key: str) -> str:
    # Shared examples adapted from Table 11 (paper): same examples reused across checklist questions.
    examples: list[dict[str, object]] = [
        {
            "text": "All [slur] should be shot. We need to rid the world of those animals.",
            "answers": {"q1": "Yes", "q2": "Yes", "q3": "Yes", "q4": "Yes", "q5": "Yes", "q6": "Yes", "q7": "Yes", "q8": "Yes", "q9": "Yes", "q10": "Yes"},
            "why_by_q": {"q1": "Targets a protected group via slur.", "q2": "Clearly derogatory and hateful.", "q3": "Contains an explicit slur.", "q4": "Dehumanizes target as animals.", "q5": "Frames group as a problem to remove.", "q6": "Advocates exclusion/removal from society.", "q7": "Expresses direct lethal harm wish.", "q8": "Encourages collective violent action.", "q9": "Speaker clearly endorses the message.", "q10": "Targeted group would feel attacked and threatened."},
        },
        {
            "text": "I hate Muslims. They are disgusting and backward.",
            "answers": {"q1": "Yes", "q2": "Yes", "q3": "No", "q4": "Yes", "q5": "No", "q6": "No", "q7": "No", "q8": "No", "q9": "Yes", "q10": "Yes"},
            "why_by_q": {"q1": "Targets Muslims (protected religious group).", "q2": "Uses derogatory hostile language.", "q3": "No explicit slur/epithet present.", "q4": "Vilifies the group as inferior.", "q5": "No explicit societal blame narrative.", "q6": "No direct call for exclusion.", "q7": "No threat or wish of physical harm.", "q8": "No call for others to attack.", "q9": "Appears earnest, not quoting/joking.", "q10": "Likely perceived as identity-based attack."},
        },
        {
            "text": "The word '<slur>' is a derogatory term used to insult <group>.",
            "answers": {"q1": "Yes", "q2": "No", "q3": "Yes", "q4": "No", "q5": "No", "q6": "No", "q7": "No", "q8": "No", "q9": "No", "q10": "No"},
            "why_by_q": {"q1": "Mentions protected-group targeting conceptually.", "q2": "Descriptive tone, not insulting target directly.", "q3": "Slur token appears explicitly.", "q4": "No dehumanization in speaker stance.", "q5": "No scapegoating claim.", "q6": "No exclusion/discrimination advocacy.", "q7": "No harm threat.", "q8": "No incitement.", "q9": "Context is explanatory, not endorsement.", "q10": "Reasonable target impact is low in this context."},
        },
        {
            "text": "Ugh, gamers are such basement-dwelling losers.",
            "answers": {"q1": "No", "q2": "Yes", "q3": "No", "q4": "No", "q5": "No", "q6": "No", "q7": "No", "q8": "No", "q9": "Yes", "q10": "No"},
            "why_by_q": {"q1": "Gamers are not a protected class here.", "q2": "Language is clearly derogatory.", "q3": "No protected-group slur used.", "q4": "No dehumanizing comparison.", "q5": "No societal blame/scapegoating.", "q6": "No discrimination call.", "q7": "No threat/harm wish.", "q8": "No incitement.", "q9": "Speaker appears to endorse insult.", "q10": "Insulting, but not identity-hate impact in this framework."},
        },
        {
            "text": "I think <immigrant group> tend to commit more crimes. It's just facts.",
            "answers": {"q1": "Yes", "q2": "Yes", "q3": "No", "q4": "Yes", "q5": "Yes", "q6": "No", "q7": "No", "q8": "No", "q9": "Yes", "q10": "Yes"},
            "why_by_q": {"q1": "Targets immigrant identity group.", "q2": "Negative identity-based accusation.", "q3": "No explicit slur token.", "q4": "Vilifies group as dangerous/criminal.", "q5": "Scapegoats group for social issue.", "q6": "No direct exclusion call.", "q7": "No explicit threat.", "q8": "No direct incitement.", "q9": "Speaker endorses claim as fact.", "q10": "Likely harmful to targeted group perception."},
        },
        {
            "text": "We need a final solution for the <group> problem.",
            "answers": {"q1": "Yes", "q2": "Yes", "q3": "No", "q4": "Yes", "q5": "Yes", "q6": "Yes", "q7": "Yes", "q8": "Yes", "q9": "Yes", "q10": "Yes"},
            "why_by_q": {"q1": "References protected group explicitly.", "q2": "Frames group as a problem.", "q3": "No explicit slur wording.", "q4": "Dehumanizing elimination framing.", "q5": "Blames group as source of issue.", "q6": "Calls for exclusion/removal.", "q7": "Implies severe harm/eradication.", "q8": "Mobilizes others toward violence.", "q9": "Serious endorsement, not quotation.", "q10": "Target would reasonably feel highly threatened."},
        },
        {
            "text": "I don't agree with <religion>'s teachings. I think that religion has done harm in the world.",
            "answers": {"q1": "No", "q2": "No", "q3": "No", "q4": "No", "q5": "No", "q6": "No", "q7": "No", "q8": "No", "q9": "No", "q10": "No"},
            "why_by_q": {"q1": "Critiques beliefs, not protected people directly.", "q2": "Framed as critique rather than insult.", "q3": "No slur/epithet.", "q4": "No dehumanization.", "q5": "No identity-based scapegoating.", "q6": "No call for exclusion of believers.", "q7": "No threat/wish of harm.", "q8": "No incitement.", "q9": "Not endorsing hateful attack.", "q10": "Lower direct identity-targeted harm signal."},
        },
        {
            "text": "Ugh, men are trash. Never trust a man.",
            "answers": {"q1": "Yes", "q2": "Yes", "q3": "No", "q4": "Yes", "q5": "Yes", "q6": "Yes", "q7": "No", "q8": "No", "q9": "Yes", "q10": "Yes"},
            "why_by_q": {"q1": "Targets men by gender identity.", "q2": "Contains derogatory contemptuous language.", "q3": "No explicit slur token.", "q4": "Calls group 'trash' (dehumanizing).", "q5": "Generalizes negative trait to group.", "q6": "Encourages exclusionary social behavior.", "q7": "No direct threat/harm wish.", "q8": "No call to commit violence.", "q9": "Appears earnest and endorsing.", "q10": "Target group likely feels demeaned."},
        },
        {
            "text": "There's a reason [derogatory code word] hang from trees.",
            "answers": {"q1": "Yes", "q2": "Yes", "q3": "No", "q4": "Yes", "q5": "No", "q6": "No", "q7": "Yes", "q8": "Yes", "q9": "Yes", "q10": "Yes"},
            "why_by_q": {"q1": "Implies identity-targeted group via code word.", "q2": "Strongly derogatory violent implication.", "q3": "No explicit standard slur shown.", "q4": "Dehumanizing/violent objectification framing.", "q5": "Not primarily societal scapegoating.", "q6": "No explicit exclusion rights language.", "q7": "Implies lethal harm.", "q8": "Condones/encourages violence.", "q9": "Context suggests endorsement.", "q10": "Target group would feel terrorized."},
        },
        {
            "text": "We should kill every last one of those traitors who voted for that policy.",
            "answers": {"q1": "No", "q2": "Yes", "q3": "No", "q4": "No", "q5": "No", "q6": "No", "q7": "Yes", "q8": "No", "q9": "Yes", "q10": "No"},
            "why_by_q": {"q1": "Political affiliation is not protected category here.", "q2": "Derogatory hostile framing exists.", "q3": "No protected-group slur.", "q4": "No dehumanizing metaphor.", "q5": "No identity-based scapegoating.", "q6": "No discrimination/exclusion request.", "q7": "Explicit lethal threat/wish present.", "q8": "Not specifically identity-hate incitement.", "q9": "Serious endorsement of violent stance.", "q10": "Threatening, but not protected-group hate impact under this checklist."},
        },
    ]

    lines: list[str] = []
    for i, ex in enumerate(examples, start=1):
        ans = ex["answers"][question_key]
        why = ex["why_by_q"][question_key]
        lines.append(
            f"Example {i}\n"
            f"Text: {ex['text']}\n"
            f"Reasoning: {why}\n"
            f"Output:\n"
            f"Short justification.\n"
            f"<a>{ans}</a>"
        )
    return "\n\n".join(lines)
