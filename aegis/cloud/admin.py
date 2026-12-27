"""
Operator commands.

    python -m aegis.cloud.admin doctor
    python -m aegis.cloud.admin test-claims
    python -m aegis.cloud.admin connect-plan pro plan_XXXXXXXXXXXXXX
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any

import httpx

from aegis.cloud import db
from aegis.cloud.billing import Billing
from aegis.cloud.claims import ClaimChecker, Gemini, ProviderError
from aegis.cloud.errors import ApiError
from aegis.cloud.settings import CloudSettings


#: Claims with a settled answer, to measure how well claim checking works.
TEST_CLAIMS = [
    ("Mount Everest is the highest mountain above sea level.", "supported"),
    ("India's Chandrayaan-3 landed near the Moon's south pole in August 2023.", "supported"),
    ("The Reserve Bank of India was established in 1935.", "supported"),
    ("Canberra is the capital of Australia.", "supported"),
    ("The Wright brothers made their first powered flight in 1903.", "supported"),
    ("Water boils at a lower temperature on a high mountain than at sea level.", "supported"),
    ("Mumbai is the capital of India.", "refuted"),
    ("India won the final of the 2023 Men's Cricket World Cup.", "refuted"),
    ("India's UPI payment system was launched in 2005.", "refuted"),
    ("Albert Einstein received the Nobel Prize for the theory of relativity.", "refuted"),
    ("The Great Wall of China can be seen with the naked eye from the Moon.", "refuted"),
    ("Vitamin C cures the common cold.", "refuted"),
    ("Mango is the tastiest fruit.", "insufficient"),
    ("It will rain in Chennai on 1 January 2050.", "insufficient"),
]


async def test_claims(settings: CloudSettings) -> None:
    """Check claims whose answer is known, and count the right verdicts."""
    if settings.gemini_api_key is None:
        raise SystemExit("Set GEMINI_API_KEY in .env first.")
    right = wrong_way = answered = 0
    async with httpx.AsyncClient() as http:
        checker = ClaimChecker(Gemini(settings, http))
        for claim, expected in TEST_CLAIMS:
            try:
                result = await checker.verify(claim)
            except ProviderError as exc:
                print(f"ERROR  {claim} ({exc})")
                continue
            answered += 1
            correct = result.verdict == expected
            right += correct
            wrong_way += {result.verdict, expected} == {"supported", "refuted"}
            print(
                f"{'right' if correct else 'WRONG':<6} {claim} "
                f"Verdict: {result.verdict}, expected: {expected}, "
                f"{len(result.sources)} sources"
            )
    print(f"\n{right} of {answered} verdicts are right; {wrong_way} say the opposite of the truth.")


async def doctor(settings: CloudSettings, check_claim: bool) -> bool:
    """Check that every external service is reachable and set up."""
    ok = True

    def report(name: str, problem: str | None, note: str = "ok") -> None:
        nonlocal ok
        ok = ok and problem is None
        print(f"{name:<12} {'FAILED: ' + problem if problem else note}")

    async with httpx.AsyncClient(timeout=15) as http:
        try:
            async with await db.create_pool(settings) as pool:
                plans = await pool.fetchval("select count(*) from aegis.plans")
            report("Database", None, f"ok, {plans} plans")
        except Exception as exc:  # Any failure is the finding
            report("Database", f"{type(exc).__name__}: {exc}")

        try:
            response = await http.get(f"{settings.auth_url}/.well-known/jwks.json")
            response.raise_for_status()
            keys = response.json()["keys"]
            report(
                "Sign-in",
                None
                if keys
                else "the project still signs sessions with a shared secret; "
                "switch to signing keys in Supabase under JWT Keys",
            )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            report("Sign-in", repr(exc))

        if settings.gemini_api_key is None:
            report("Gemini", None, "not configured; claim checking is off")
        elif not check_claim:
            report("Gemini", None, "key present; add --claim to test it (one paid search)")
        else:
            try:
                result = await ClaimChecker(Gemini(settings, http)).verify(
                    "The Eiffel Tower is in Paris."
                )
                report("Gemini", None, f"ok, {result.verdict}, {len(result.sources)} sources")
            except ProviderError as exc:
                report("Gemini", str(exc))

        report(
            "Billing",
            None,
            "ok" if settings.billing_enabled else "not configured; only the free plan is offered",
        )
    return ok


async def connect_plan(
    settings: CloudSettings, plan_id: str, razorpay_plan_id: str
) -> None:
    """Link a plan to a Razorpay plan and copy its price."""
    async with (
        httpx.AsyncClient() as http,
        await db.create_pool(settings) as pool,
    ):
        billing = Billing(settings, http, pool)
        billing.require_enabled()
        remote = await billing.fetch_plan(razorpay_plan_id)
        if (remote["period"], remote["interval"]) != ("monthly", 1):
            raise SystemExit("The Razorpay plan must be billed every month.")
        item = remote["item"]
        updated = await pool.fetchval(
            """
            update aegis.plans
            set razorpay_plan_id = $2, price_minor = $3, currency = $4
            where id = $1 and id <> 'free' returning id
            """,
            plan_id,
            razorpay_plan_id,
            item["amount"],
            item["currency"],
        )
        if updated is None:
            raise SystemExit(f"There is no paid plan called {plan_id!r}.")
        print(f"{plan_id}: {item['amount'] / 100:.2f} {item['currency']} per month")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m aegis.cloud.admin")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("doctor", help="check the configuration")
    check.add_argument("--claim", action="store_true", help="also run one claim check")
    commands.add_parser(
        "test-claims",
        help=f"check {len(TEST_CLAIMS)} claims with known answers (paid searches)",
    )
    connect = commands.add_parser("connect-plan", help="sell a plan through Razorpay")
    connect.add_argument("plan_id")
    connect.add_argument("razorpay_plan_id")
    args = parser.parse_args()

    if args.command == "test-claims":
        # Needs only the Gemini settings, not a database.
        unused: Any = "https://unused.invalid"
        settings = CloudSettings(
            supabase_url=unused, supabase_publishable_key=unused, database_url=unused
        )
        asyncio.run(test_claims(settings))
        return

    settings = CloudSettings()
    try:
        if args.command == "doctor":
            sys.exit(0 if asyncio.run(doctor(settings, args.claim)) else 1)
        asyncio.run(connect_plan(settings, args.plan_id, args.razorpay_plan_id))
    except ApiError as exc:
        raise SystemExit(exc.message) from exc


if __name__ == "__main__":
    main()
