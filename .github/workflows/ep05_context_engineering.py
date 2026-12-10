"""Episode 05 - Data Services & Context Engineering: the economics of feeding AI the right information.

Retrieve -> dedupe -> filter (relevance, freshness, classification) -> pack to a
token budget by relevance-per-token. Then price the difference.
"""
from aifinops.catalog import DataClass, default_catalog
from aifinops.domains.context import BM25Retriever, Chunk, ContextPacker, context_precision, context_savings

kb = [
    Chunk("refund-policy", "Refunds are issued within 14 days of purchase for annual plans. Monthly plans are not refundable.", "policy.md"),
    Chunk("refund-policy-copy", "Refunds are issued within 14 days of purchase for annual plans. Monthly plans are not refundable.", "policy-old.md", age_days=400),
    Chunk("refund-howto", "To issue a refund, open the billing console, find the invoice, and choose Refund. Annual plans refund pro rata after 14 days.", "howto.md"),
    Chunk("sso-setup", "Configure SSO by uploading the IdP metadata in Settings > Security.", "sso.md"),
    Chunk("pricing", "Annual plans are billed upfront. Monthly plans renew on the purchase date.", "pricing.md", age_days=30),
    Chunk("exec-comp", "Executive compensation bands for 2026 refunds of bonuses.", "hr.md", data_class=DataClass.RESTRICTED),
    Chunk("outage-2024", "Incident report: billing outage in 2024 delayed refunds for six hours.", "incident.md", age_days=700),
] + [Chunk(f"boiler-{i}", "Our company values customer obsession and annual plans. " * 30, "handbook.md") for i in range(6)]

query = "how do I refund an annual plan customer"
candidates = BM25Retriever(kb).search(query, k=20)
packer = ContextPacker(token_budget=250, max_age_days=365, max_data_class=DataClass.CONFIDENTIAL)
res = packer.pack(candidates)

print(f"Retrieved {len(candidates)} chunks, {res.tokens_in} tokens -> packed {len(res.chunks)} chunks, "
      f"{res.tokens_out} tokens ({res.reduction:.0%} less). Dropped: {res.dropped}")
print("Kept:", [c.id for c in res.chunks])
print(f"Context precision: naive {context_precision(candidates, {'refund-policy', 'refund-howto', 'pricing'}):.0%} "
      f"-> packed {context_precision(res.chunks, {'refund-policy', 'refund-howto', 'pricing'}):.0%}")

m = default_catalog()["frontier-l"]
s = context_savings(m, res.tokens_in, res.tokens_out, calls_per_month=1_000_000)
print(f"At 1M calls/month on {m.id}: ${s['usd_saved_per_month']:,.0f}/month saved on input tokens alone")
