"""
Workout Plan Generator
A single-page Streamlit app that creates personalized weekly workout plans
using the Groq API.
"""

from __future__ import annotations

import os

import streamlit as st
from groq import Groq
from groq import APIError, APIConnectionError, RateLimitError, AuthenticationError
from dotenv import load_dotenv

GOALS: list[str] = [
    "Build muscle",
    "Lose fat",
    "General fitness",
    "Improve endurance",
]
EXPERIENCE_LEVELS: list[str] = ["Beginner", "Intermediate", "Advanced"]
EQUIPMENT_OPTIONS: list[str] = [
    "No equipment",
    "Home dumbbells",
    "Full gym",
]


def build_workout_prompt(
    fitness_goal: str,
    experience_level: str,
    days_per_week: int,
    equipment: str,
    limitations: str,
    variation: int = 0,
) -> str:
    """Build a detailed prompt from the user's structured fitness inputs."""
    limitation_text = limitations.strip() or "None provided"

    return f"""
Create a practical, personalized ONE-WEEK workout plan using the profile below.

USER PROFILE
- Fitness goal: {fitness_goal}
- Experience level: {experience_level}
- Training days available: {days_per_week} days per week
- Equipment available: {equipment}
- Injuries, limitations, or movements to avoid: {limitation_text}

NON-NEGOTIABLE CONSTRAINTS
1. Schedule exactly {days_per_week} training day(s), labelled Day 1 through Day {days_per_week}.
2. Respect the listed equipment. Do not prescribe equipment the user does not have.
   - No equipment: use bodyweight movements and safe household-free alternatives.
   - Home dumbbells: use bodyweight and dumbbell exercises only.
   - Full gym: gym machines, barbells, cables, dumbbells, and bodyweight are available.
3. Treat every stated injury or limitation as a strict constraint. Do not prescribe the
   restricted movement or a close variation that creates the same issue. If a limitation
   is unclear, choose conservative alternatives and advise the user to consult a qualified
   healthcare professional before attempting movements that cause symptoms.
4. Match exercise complexity, volume, and intensity to the experience level.
5. Make the weekly workload recoverable. Include rest/recovery days between sessions where
   appropriate, and do not train the same muscle group hard on consecutive days.
6. Align exercise selection and conditioning with the stated fitness goal.
7. Do not diagnose, provide medical treatment, or make medical claims.
8. If limitations were provided, append a brief, clearly worded safety disclaimer that the
   plan is general fitness information and is not medical advice.

OUTPUT FORMAT
Start with a short summary of the training approach. Then provide one section for each
training day, using this exact structure:

## Day N — [focus]
| Exercise | Sets | Reps / Duration | Rest | Notes |
|---|---:|---:|---:|---|

After each day's table, include a brief warm-up and cool-down suggestion. Specify a
reasonable effort target (for example, reps in reserve or perceived exertion) where useful.
Then include:
- **Weekly progression:** how to progress safely over the next 2–4 weeks.
- **Recovery:** practical sleep, rest-day, and recovery guidance.
- **How to adapt:** what to do if an exercise is unavailable or uncomfortable.
- **Safety note:** include the limitation disclaimer when applicable.

Keep the plan specific and actionable. Give sets, reps or duration, rest periods, and
exercise names. Avoid vague instructions such as "do some cardio." Do not add extra
training days beyond the requested number.

Variation request number: {variation}. If this is greater than zero, provide a meaningfully
different exercise selection or weekly arrangement while preserving every constraint.
""".strip()


def generate_workout_plan(
    fitness_goal: str,
    experience_level: str,
    days_per_week: int,
    equipment: str,
    limitations: str = "",
    variation: int = 0,
) -> str:
    """
    Generate a workout plan with Groq.

    Raises a ValueError for invalid inputs and a RuntimeError for API or
    malformed-response failures so the Streamlit UI can display friendly errors.
    """

    load_dotenv()
    
    if fitness_goal not in GOALS:
        raise ValueError("Please select a valid fitness goal.")
    if experience_level not in EXPERIENCE_LEVELS:
        raise ValueError("Please select a valid experience level.")
    if not isinstance(days_per_week, int) or not 1 <= days_per_week <= 7:
        raise ValueError("Choose between 1 and 7 workout days per week.")
    if equipment not in EQUIPMENT_OPTIONS:
        raise ValueError("Please select a valid equipment option.")

    # Prefer an environment variable. Accessing st.secrets when no
    # secrets.toml exists can raise StreamlitSecretNotFoundError.
    # Streamlit raises StreamlitSecretNotFoundError when no secrets.toml exists.
    # Check the environment first, then safely try Streamlit secrets.
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        try:
            api_key = st.secrets.get("GROQ_API_KEY", "").strip()
        except Exception:
            api_key = ""
    if not api_key:
        raise RuntimeError(
            "Groq API key not found. Add GROQ_API_KEY to your environment "
            "or Streamlit secrets."
        )

    prompt = build_workout_prompt(
        fitness_goal=fitness_goal,
        experience_level=experience_level,
        days_per_week=days_per_week,
        equipment=equipment,
        limitations=limitations,
        variation=variation,
    )

    try:
        
        client = Groq()
        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a careful, evidence-informed fitness programming "
                        "assistant. Follow user constraints exactly. Never invent "
                        "medical advice. Produce clear Markdown and practical plans."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.7 if variation == 0 else 0.85,
            max_tokens=3000,
        )

        if not completion.choices:
            raise RuntimeError("The AI returned no response. Please try again.")

        response = completion.choices[0].message.content
        if not isinstance(response, str) or not response.strip():
            raise RuntimeError(
                "The AI returned an empty or malformed plan. Please try again."
            )
        return response.strip()

    except AuthenticationError as exc:
        raise RuntimeError(
            "Groq rejected the API key. Check that GROQ_API_KEY is correct."
        ) from exc
    except RateLimitError as exc:
        raise RuntimeError(
            "Groq rate limit reached. Wait a moment and try again."
        ) from exc
    except APIConnectionError as exc:
        raise RuntimeError(
            "Could not connect to Groq. Check your internet connection and retry."
        ) from exc
    except APIError as exc:
        error_message = getattr(exc, "message", str(exc))
        status_code = getattr(exc, "status_code", "Unknown")

        raise RuntimeError(
            f"Groq API Error (Status: {status_code}): {error_message}"
        ) from exc
    except Exception as exc:
        # Keep unexpected failures friendly in the UI while preserving the cause.
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(
            "Something went wrong while generating the plan. Please try again."
        ) from exc


def main() -> None:
    """Render the Streamlit interface."""
    st.set_page_config(
        page_title="Workout Plan Generator",
        page_icon="💪",
        layout="wide",
    )

    st.title("💪 Workout Plan Generator")
    st.write(
        "Tell us about your goals, experience, schedule, and equipment. "
        "The AI will build a weekly plan around your constraints."
    )

    with st.form("workout_profile"):
        left, right = st.columns(2)

        with left:
            fitness_goal = st.selectbox("Fitness goal", GOALS)
            experience_level = st.selectbox(
                "Experience level", EXPERIENCE_LEVELS
            )
            days_per_week = st.slider(
                "Days available per week", min_value=1, max_value=7, value=3
            )

        with right:
            equipment = st.selectbox("Equipment access", EQUIPMENT_OPTIONS)
            limitations = st.text_area(
                "Injuries or limitations (optional)",
                placeholder="Example: bad knees; avoid jumping and deep lunges",
                help=(
                    "List movements to avoid or any relevant limitations. "
                    "The generator will treat these as constraints."
                ),
            )

        submitted = st.form_submit_button(
            "Generate Plan", type="primary", use_container_width=True
        )

    if submitted:
        if not fitness_goal or not experience_level or not equipment:
            st.error("Please complete all required selections.")
            return
        if not 1 <= days_per_week <= 7:
            st.error("Choose between 1 and 7 workout days per week.")
            return

        with st.spinner("Building your personalized workout plan..."):
            try:
                plan = generate_workout_plan(
                    fitness_goal=fitness_goal,
                    experience_level=experience_level,
                    days_per_week=days_per_week,
                    equipment=equipment,
                    limitations=limitations,
                    variation=0,
                )
                st.session_state["last_plan"] = plan
                st.session_state["last_profile"] = {
                    "goal": fitness_goal,
                    "experience": experience_level,
                    "days": days_per_week,
                    "equipment": equipment,
                    "limitations": limitations,
                }
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
                return

    if "last_plan" in st.session_state:
        st.divider()
        st.subheader("Your weekly workout plan")
        profile = st.session_state.get("last_profile", {})
        st.caption(
            f"{profile.get('goal', '')} · {profile.get('experience', '')} · "
            f"{profile.get('days', '')} days/week · {profile.get('equipment', '')}"
        )
        st.markdown(st.session_state["last_plan"])

        st.download_button(
            "Download plan as Markdown",
            data=st.session_state["last_plan"],
            file_name="my_workout_plan.md",
            mime="text/markdown",
            use_container_width=True,
        )

        if st.button("Regenerate a different version"):
            with st.spinner("Generating another version..."):
                try:
                    previous = st.session_state.get("last_profile", {})
                    new_plan = generate_workout_plan(
                        fitness_goal=previous["goal"],
                        experience_level=previous["experience"],
                        days_per_week=previous["days"],
                        equipment=previous["equipment"],
                        limitations=previous.get("limitations", ""),
                        variation=1,
                    )
                    st.session_state["last_plan"] = new_plan
                    st.rerun()
                except (ValueError, RuntimeError) as exc:
                    st.error(str(exc))

    st.caption(
        "Disclaimer: This tool provides general fitness information, not medical "
        "advice. Stop any exercise that causes pain and consult a qualified "
        "professional about injuries or health concerns."
    )


if __name__ == "__main__":
    main()
