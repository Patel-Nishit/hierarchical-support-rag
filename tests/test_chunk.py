from support_rag.chunk import chunk_page, extract_terms, split_text
from support_rag.parse import Page, Section, make_section


def test_split_keeps_code_blocks_whole():
    code = "```py\n" + "x = 1\n" * 20 + "```"
    text = "Para one.\n\n" + code + "\n\nPara two."
    pieces = split_text(text, max_chars=150)
    assert all(len(p) <= 150 for p in pieces)
    assert any(code in p for p in pieces)  # code block not cut in half


def test_split_hard_cuts_oversized_block():
    pieces = split_text("a" * 500, max_chars=200)
    assert [len(p) for p in pieces] == [200, 200, 100]


def test_extract_terms_table_by_last_column_and_bracketed_bullets():
    text = (
        "- **Postgres database** (optional) - Stored in the audit_log_entries table, searchable via SQL.\n\n"
        "| Action | Description |\n| --- | --- |\n| `user_deleted` | User account deleted |\n\n"
        "| Name | Type | Default |\n|---|---|---|\n| `timeout` | int | 30 |\n"  # last column is not a definition
    )
    terms = extract_terms(text)
    assert [(t, s) for t, _, s in terms] == [("Postgres database", "bold_list"), ("user_deleted", "table")]


def test_extract_terms():
    text = (
        "- **RLS**: Row Level Security restricts which rows a user can read.\n"
        "- **Auth & policies are applied to every request** - long feature bullet, not a term.\n\n"
        "| Name | Description |\n|---|---|\n| `anon` | Key for public, unauthenticated access. |\n"
    )
    terms = extract_terms(text)
    assert [(t, s) for t, _, s in terms] == [("RLS", "bold_list"), ("anon", "table")]


def test_custom_anchor():
    s = make_section("Features [#rest-api-overview]")
    assert (s.heading, s.anchor) == ("Features", "rest-api-overview")
    assert make_section("With email").anchor == "with-email"
    s = make_section("Call an endpoint every minute with [pg_cron](/docs/guides/database/extensions/pg_cron)")
    assert (s.heading, s.anchor) == ("Call an endpoint every minute with pg_cron", "call-an-endpoint-every-minute-with-pg_cron")


def test_chunk_tree_and_metadata():
    page = Page(
        path="auth/passwords.mdx",
        url="https://supabase.com/docs/guides/auth/passwords",
        title="Password-based Auth",
        subtitle="Sign in with a password.",
        description="",
        intro="Intro.",
        sections=[
            Section(heading="With email", anchor="with-email", text="", subsections=[
                Section(heading="Sign up", anchor="sign-up",
                        text="- **PKCE**: A flow that exchanges a code for a session securely."),
            ]),
        ],
    )
    chunks = chunk_page(page, commit="abc123")
    levels = {c.level: c for c in chunks}
    assert set(levels) == {"page", "section", "subsection", "term"}

    page_c, sec, sub, term = levels["page"], levels["section"], levels["subsection"], levels["term"]
    assert page_c.parent_id is None
    assert sec.parent_id == page_c.node_id
    assert sub.parent_id == sec.node_id
    assert term.parent_id == sub.node_id  # a term points at the node it was found in
    assert "Covers:\n- Sign up" in sec.text  # empty section still gets an outline
    assert sub.embed_text.startswith("Password-based Auth > With email > Sign up\n\n")
    assert sub.metadata["url"].endswith("#sign-up")
    assert sub.metadata["category"] == "auth"
    assert term.metadata["term"] == "PKCE"
    # deterministic ids: same input, same ids
    assert [c.id for c in chunk_page(page, "abc123")] == [c.id for c in chunks]


def test_enrichment_adds_summary_and_filters_terms():
    page = Page(path="x.mdx", url="u", title="T", subtitle="", description="", intro=(
        "- **PKCE**: A flow that exchanges a code for a session securely.\n"
        "- **Production**: Only production users are shown in this view."), sections=[])
    plain = chunk_page(page, "c")
    assert {c.metadata.get("term") for c in plain if c.level == "term"} == {"PKCE", "Production"}

    enriched = chunk_page(page, "c", {"summary": "How PKCE works.", "real_terms": ["PKCE"]})
    assert {c.metadata.get("term") for c in enriched if c.level == "term"} == {"PKCE"}
    page_chunk = next(c for c in enriched if c.level == "page")
    assert "How PKCE works." in page_chunk.text and page_chunk.metadata["has_summary"]
