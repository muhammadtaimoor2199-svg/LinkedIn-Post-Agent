import os
import re
import secrets
from urllib.parse import urlencode

import requests
import streamlit as st
from groq import Groq

# ---------------------------------------------------------------------------
# Page & Style Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LinkedIn Post Agent",
    page_icon="💼",
    layout="centered",
)

LINKEDIN_AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
LINKEDIN_TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
LINKEDIN_USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
LINKEDIN_POSTS_URL = "https://api.linkedin.com/rest/posts"
LINKEDIN_API_VERSION = "202606"
LINKEDIN_SCOPES = "openid profile w_member_social"
GROQ_MODEL = "openai/gpt-oss-120b"

SYSTEM_PROMPT = """You are an expert LinkedIn SEO strategist and B2B inbound lead-generation copywriter.
Write a high-performing LinkedIn post on the user's topic that strictly follows this structure:
1. Hook (first 2 lines): A punchy, curiosity-driven, keyword-rich 2-line opening that stops the scroll before the "See more" fold.
2. Body: Scannable, practical, high-signal insights with short paragraphs, concrete takeaways, and clean bullet points where helpful. Avoid fluff, clichés, and generic filler.
3. Call to Action (CTA): A low-friction comment or DM prompt that invites genuine conversation or inbound leads.
4. Hashtags: End with 3 to 5 relevant, high-intent hashtags.

Output only the post text itself, with no preamble or meta-commentary."""


# ---------------------------------------------------------------------------
# Developer Configuration & Secret Sanitization
# ---------------------------------------------------------------------------
def _clean_ascii_secret(value: str) -> str:
    """Strip whitespace and accidental non-ASCII characters to prevent httpx header errors."""
    return "".join(ch for ch in value.strip() if ord(ch) < 128)


def get_config(key: str) -> str:
    """Read configuration strictly from st.secrets with os.environ fallback."""
    raw = ""
    try:
        if key in st.secrets:
            raw = str(st.secrets[key])
    except Exception:
        pass
    if not raw:
        raw = os.environ.get(key, "")
    return _clean_ascii_secret(raw)


def load_app_config() -> dict[str, str]:
    return {
        "GROQ_API_KEY": get_config("GROQ_API_KEY"),
        "LINKEDIN_CLIENT_ID": get_config("LINKEDIN_CLIENT_ID"),
        "LINKEDIN_CLIENT_SECRET": get_config("LINKEDIN_CLIENT_SECRET"),
        "LINKEDIN_REDIRECT_URI": get_config("LINKEDIN_REDIRECT_URI"),
    }


# ---------------------------------------------------------------------------
# LinkedIn Native Unicode Formatting Engine
# ---------------------------------------------------------------------------
def _to_unicode_style(
    text: str, upper_base: int, lower_base: int, digit_base: int | None = None
) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 65 <= code <= 90:  # A-Z
            out.append(chr(upper_base + (code - 65)))
        elif 97 <= code <= 122:  # a-z
            out.append(chr(lower_base + (code - 97)))
        elif digit_base is not None and 48 <= code <= 57:  # 0-9
            out.append(chr(digit_base + (code - 48)))
        else:
            out.append(ch)
    return "".join(out)


def _bold(text: str) -> str:
    return _to_unicode_style(text, 0x1D5D4, 0x1D5EE, 0x1D7EC)


def _italic(text: str) -> str:
    return _to_unicode_style(text, 0x1D608, 0x1D622, None)


def _bold_italic(text: str) -> str:
    return _to_unicode_style(text, 0x1D63C, 0x1D656, 0x1D7EC)


def format_for_linkedin(text: str) -> str:
    """Convert Markdown formatting into LinkedIn-native Unicode styles and clean bullets."""
    if not text:
        return ""

    # Strip code fences (```lang or ```)
    text = re.sub(r"^\s*```[^\n]*\n?", "", text, flags=re.MULTILINE)
    text = text.replace("```", "")

    # Strip horizontal rules (---, ***, ___)
    text = re.sub(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$", "", text, flags=re.MULTILINE)

    # Protect http:// and https:// URLs before transforming //highlighted// or _italic_
    urls: list[str] = []

    def _protect_url(match: re.Match) -> str:
        urls.append(match.group(0))
        return f"\x00URL{len(urls) - 1}\x00"

    text = re.sub(r"https?://[^\s<>()]+", _protect_url, text)

    # Convert Markdown bullets (- or *) to clean • bullets before inline italic matching
    text = re.sub(r"^\s*[-*]\s+", "• ", text, flags=re.MULTILINE)

    # Convert Markdown headings (# Heading) to Unicode Bold
    text = re.sub(
        r"^\s{0,3}#{1,6}\s+(.+?)\s*#*$",
        lambda m: _bold(m.group(1)),
        text,
        flags=re.MULTILINE,
    )

    # Bold italic: ***text*** and ___text___
    text = re.sub(r"\*\*\*(.+?)\*\*\*", lambda m: _bold_italic(m.group(1)), text)
    text = re.sub(r"(?<!\w)___(.+?)___(?!\w)", lambda m: _bold_italic(m.group(1)), text)

    # Bold: **text**, __text__, and //highlighted//
    text = re.sub(r"\*\*(.+?)\*\*", lambda m: _bold(m.group(1)), text)
    text = re.sub(r"(?<!\w)__(.+?)__(?!\w)", lambda m: _bold(m.group(1)), text)
    text = re.sub(r"//([^\n/]+?)//", lambda m: _bold(m.group(1)), text)

    # Italic: *text* and _text_
    text = re.sub(
        r"\*([^\s*\n][^*\n]*?[^\s*\n]|[^\s*\n])\*",
        lambda m: _italic(m.group(1)),
        text,
    )
    text = re.sub(
        r"(?<!\w)_([^\s_\n][^_\n]*?[^\s_\n]|[^\s_\n])_(?!\w)",
        lambda m: _italic(m.group(1)),
        text,
    )

    # Restore protected URLs
    for idx, url in enumerate(urls):
        text = text.replace(f"\x00URL{idx}\x00", url)

    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# LinkedIn Chunking Engine (Unlimited Post Length)
# ---------------------------------------------------------------------------
def _split_raw_chunks(text: str, limit: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
    chunks: list[str] = []
    current = ""

    def _flush_current() -> None:
        nonlocal current
        if current:
            chunks.append(current)
            current = ""

    def _append_unit(unit: str, sep: str) -> None:
        nonlocal current
        candidate = f"{current}{sep}{unit}" if current else unit
        if len(candidate) <= limit:
            current = candidate
            return

        _flush_current()
        if len(unit) <= limit:
            current = unit
            return

        sentences = re.split(r"(?<=[.!?])\s+", unit)
        for sent in sentences:
            if not sent:
                continue
            cand_s = f"{current} {sent}".strip() if current else sent
            if len(cand_s) <= limit:
                current = cand_s
            else:
                _flush_current()
                if len(sent) <= limit:
                    current = sent
                else:
                    for word in sent.split():
                        cand_w = f"{current} {word}".strip() if current else word
                        if len(cand_w) <= limit:
                            current = cand_w
                        else:
                            _flush_current()
                            if len(word) <= limit:
                                current = word
                            else:
                                for i in range(0, len(word), limit):
                                    part = word[i : i + limit]
                                    if len(part) == limit:
                                        chunks.append(part)
                                    else:
                                        current = part

    for para in paragraphs:
        if len(para) <= limit:
            _append_unit(para, "\n\n")
        else:
            for line in [ln.strip() for ln in para.splitlines() if ln.strip()]:
                _append_unit(line, "\n")

    _flush_current()
    return chunks


def split_into_linkedin_chunks(text: str, max_chars: int = 2950) -> list[str]:
    """Return a single post if <= 3,000 chars, or split into <= max_chars parts with (1/N) prefixes."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= 3000:
        return [cleaned]

    prefix_reserve = 10  # Accommodates up to "(99/99)\n\n"
    while True:
        raw_chunks = _split_raw_chunks(cleaned, max_chars - prefix_reserve)
        total = len(raw_chunks)
        max_prefix_len = len(f"({total}/{total})\n\n")
        if max_prefix_len <= prefix_reserve:
            return [
                f"({idx}/{total})\n\n{chunk}"
                for idx, chunk in enumerate(raw_chunks, start=1)
            ]
        prefix_reserve = max_prefix_len


# ---------------------------------------------------------------------------
# LinkedIn OAuth & Publishing Helpers
# ---------------------------------------------------------------------------
def build_linkedin_auth_url(client_id: str, redirect_uri: str) -> str:
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": secrets.token_urlsafe(16),
        "scope": LINKEDIN_SCOPES,
    }
    return f"{LINKEDIN_AUTH_URL}?{urlencode(params)}"


def exchange_code_for_token(
    code: str, client_id: str, client_secret: str, redirect_uri: str
) -> dict:
    response = requests.post(
        LINKEDIN_TOKEN_URL,
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "client_id": client_id,
            "client_secret": client_secret,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=20,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"Token exchange failed (HTTP {response.status_code}): {response.text}"
        )
    return response.json()


def fetch_linkedin_userinfo(access_token: str) -> tuple[str, str]:
    response = requests.get(
        LINKEDIN_USERINFO_URL,
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=20,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"Userinfo request failed (HTTP {response.status_code}): {response.text}"
        )
    data = response.json()
    sub = data.get("sub", "")
    if not sub:
        raise RuntimeError(f"Missing 'sub' in userinfo response: {data}")
    display_name = (
        data.get("name")
        or f"{data.get('given_name', '')} {data.get('family_name', '')}".strip()
        or "LinkedIn User"
    )
    return f"urn:li:person:{sub}", display_name


def publish_linkedin_post(access_token: str, author_urn: str, commentary: str) -> str:
    headers = {
        "Authorization": f"Bearer {access_token}",
        "LinkedIn-Version": LINKEDIN_API_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
        "Content-Type": "application/json",
    }
    payload = {
        "author": author_urn,
        "commentary": commentary,
        "visibility": "PUBLIC",
        "distribution": {
            "feedDistribution": "MAIN_FEED",
            "targetEntities": [],
            "thirdPartyDistributionChannels": [],
        },
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }
    response = requests.post(
        LINKEDIN_POSTS_URL,
        headers=headers,
        json=payload,
        timeout=25,
    )
    if response.status_code not in (200, 201):
        raise RuntimeError(
            f"LinkedIn publish failed (HTTP {response.status_code}): {response.text}"
        )
    return response.headers.get("x-restli-id", "Published")


# ---------------------------------------------------------------------------
# Groq Post Generation Helper
# ---------------------------------------------------------------------------
def generate_post_with_groq(api_key: str, topic: str) -> str:
    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Write a LinkedIn post about: {topic}",
            },
        ],
        temperature=0.7,
        max_tokens=2048,
    )
    raw_content = completion.choices[0].message.content or ""
    return format_for_linkedin(raw_content)


# ---------------------------------------------------------------------------
# Main Application UI
# ---------------------------------------------------------------------------
def main() -> None:
    config = load_app_config()

    st.title("LinkedIn Post Agent")
    st.caption("Generate scroll-stopping LinkedIn posts and publish them in one click.")

    missing_keys = [k for k, v in config.items() if not v]
    if missing_keys:
        st.error(
            "This app is missing server configuration. Please ask the app administrator "
            f"to configure: {', '.join(missing_keys)}."
        )
        st.stop()

    # Initialize session state
    if "linkedin_token" not in st.session_state:
        st.session_state["linkedin_token"] = ""
    if "linkedin_urn" not in st.session_state:
        st.session_state["linkedin_urn"] = ""
    if "linkedin_name" not in st.session_state:
        st.session_state["linkedin_name"] = ""
    if "post_draft" not in st.session_state:
        st.session_state["post_draft"] = ""

    # Handle OAuth Callback (?code=... or ?error=...)
    query_params = st.query_params
    if "error" in query_params:
        err = query_params.get("error", "unknown_error")
        desc = query_params.get("error_description", "")
        st.error(f"LinkedIn authorization failed: {err} {desc}".strip())
        st.query_params.clear()
    elif "code" in query_params and not st.session_state["linkedin_token"]:
        auth_code = query_params["code"]
        with st.spinner("Connecting your LinkedIn account..."):
            try:
                token_data = exchange_code_for_token(
                    code=auth_code,
                    client_id=config["LINKEDIN_CLIENT_ID"],
                    client_secret=config["LINKEDIN_CLIENT_SECRET"],
                    redirect_uri=config["LINKEDIN_REDIRECT_URI"],
                )
                access_token = token_data.get("access_token", "")
                if not access_token:
                    raise RuntimeError(f"No access_token returned: {token_data}")

                person_urn, display_name = fetch_linkedin_userinfo(access_token)
                st.session_state["linkedin_token"] = access_token
                st.session_state["linkedin_urn"] = person_urn
                st.session_state["linkedin_name"] = display_name
                st.query_params.clear()
                st.rerun()
            except Exception as exc:
                st.query_params.clear()
                st.error(f"Could not complete LinkedIn sign-in: {exc}")

    # 1. Top Connection Bar
    if st.session_state["linkedin_token"]:
        col_status, col_btn = st.columns([4, 1], vertical_alignment="center")
        with col_status:
            st.success(
                f"Connected to LinkedIn as **{st.session_state['linkedin_name']}**"
            )
        with col_btn:
            if st.button("Disconnect", use_container_width=True):
                st.session_state["linkedin_token"] = ""
                st.session_state["linkedin_urn"] = ""
                st.session_state["linkedin_name"] = ""
                st.rerun()
    else:
        auth_url = build_linkedin_auth_url(
            client_id=config["LINKEDIN_CLIENT_ID"],
            redirect_uri=config["LINKEDIN_REDIRECT_URI"],
        )
        st.link_button(
            "Connect LinkedIn (Sign in with Google)",
            auth_url,
            type="primary",
            use_container_width=True,
        )
        st.caption(
            'Tip: You can choose **"Sign in with Google"** on LinkedIn\'s login screen.'
        )

    st.divider()

    # 2. Topic Input & Post Generation
    topic = st.text_input(
        "Enter your topic",
        placeholder="e.g., 5 lessons from automating B2B outbound with AI agents",
    )

    if st.button("Generate LinkedIn Post", type="primary", use_container_width=True):
        if not topic.strip():
            st.warning("Please enter a topic first.")
        else:
            with st.spinner("Writing your LinkedIn post..."):
                try:
                    formatted_post = generate_post_with_groq(
                        api_key=config["GROQ_API_KEY"],
                        topic=topic.strip(),
                    )
                    st.session_state["post_draft"] = formatted_post
                except Exception as exc:
                    st.error(f"Post generation failed: {exc}")

    # 3. Editable Draft, Live Character Counter & One-Click Publishing
    if st.session_state["post_draft"]:
        st.text_area(
            "Your LinkedIn Post Draft",
            key="post_draft",
            height=340,
        )

        current_text = st.session_state["post_draft"]
        char_count = len(current_text)
        preview_chunks = split_into_linkedin_chunks(current_text)
        num_parts = len(preview_chunks)

        if char_count <= 3000:
            st.caption(f"{char_count:,} / 3,000 characters (publishes as 1 post)")
        else:
            st.caption(
                f"{char_count:,} characters — will auto-split into {num_parts} sequential posts"
            )

        is_connected = bool(st.session_state["linkedin_token"])
        if st.button(
            "Publish to LinkedIn",
            type="primary",
            use_container_width=True,
            disabled=not is_connected or not current_text.strip(),
        ):
            final_formatted = format_for_linkedin(current_text)
            chunks = split_into_linkedin_chunks(final_formatted)
            published_ids: list[str] = []

            with st.spinner(
                f"Publishing {len(chunks)} post{'s' if len(chunks) > 1 else ''} to LinkedIn..."
            ):
                try:
                    for idx, chunk in enumerate(chunks, start=1):
                        post_id = publish_linkedin_post(
                            access_token=st.session_state["linkedin_token"],
                            author_urn=st.session_state["linkedin_urn"],
                            commentary=chunk,
                        )
                        published_ids.append(f"Part {idx}: {post_id}")
                    st.success(
                        f"Published {len(published_ids)} post{'s' if len(published_ids) > 1 else ''} to LinkedIn! "
                        f"({', '.join(published_ids)})"
                    )
                except Exception as exc:
                    st.error(f"Publishing error: {exc}")

        if not is_connected:
            st.info("Connect your LinkedIn account above to publish this draft.")


if __name__ == "__main__":
    main()
