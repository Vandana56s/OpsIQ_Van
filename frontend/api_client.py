
import os
import httpx


API_URL = os.getenv(
    "OPSIQ_API_URL",
    "http://127.0.0.1:8000"
)


def get_kpis():

    response = httpx.get(
        f"{API_URL}/api/kpis",
        timeout=30
    )

    response.raise_for_status()

    return response.json()


def ask_agent(
    question,
    target_date=None,
    horizon_days=7
):

    response = httpx.post(
        f"{API_URL}/api/chat",

        json={
            "question": question,

            "target_date": (
                str(target_date)
                if target_date
                else None
            ),

            "horizon_days": horizon_days
        },

        timeout=600
    )

    response.raise_for_status()

    return response.json()


def check_health():

    try:

        response = httpx.get(
            f"{API_URL}/health",
            timeout=5
        )

        return response.status_code == 200

    except httpx.HTTPError:

        return False
