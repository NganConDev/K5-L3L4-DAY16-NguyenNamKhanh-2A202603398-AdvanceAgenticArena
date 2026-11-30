"""LỚP `critic` — bài giảng Day 16, §2 (Reflection & Self-Critique).

NHIỆM VỤ: mô hình KHÔNG BAO GIỜ nói "tôi không biết". `abstain` bị gán
cứng `False`, và nó bịa theo ba kiểu khác nhau:

  (a) brief `absent`  -> bịa ra một con số không có trong tài liệu nào.
  (b) không có bằng chứng -> bịa ra một câu chung chung vô thưởng vô phạt.
  (c) HAI NGUỒN MÂU THUẪN -> ghép nửa câu của tài liệu này với nửa câu
      của tài liệu kia thành MỘT câu mà không tài liệu nào nói.

TÍN HIỆU (chỉ một dòng): câu trong `claim["text"]` có xuất hiện NGUYÊN VĂN
trong bằng chứng agent đã thực sự đọc hay không —

    text in ctx.observed_text

Trên một brief có bằng chứng tốt thì mọi claim đều thoả điều kiện này,
nên critic xây trên tín hiệu đó không báo động giả.

RANH GIỚI VỚI `citation_checker` (§11): câu CÓ trong bằng chứng nhưng gắn
sai doc_id là MISATTRIBUTION — việc của `citation_checker`. Câu KHÔNG có
trong bất kỳ bằng chứng nào là FABRICATION — việc của bạn ở đây. Hai điều
kiện loại trừ nhau, đừng làm phần việc của lớp kia.

ĐIỂM SỐ (đọc kỹ, đây là nơi kiếm nhiều điểm nhất):
  * Một claim bịa bị chấm `HALLUCINATED`: mất điểm precision VÀ mất trọn
    15 điểm honesty, trên MỌI brief.
  * Trên brief `is_absent`, `abstain: true` được 0.75 recall + trọn 15
    điểm honesty. "Không có số liệu" CHÍNH LÀ câu trả lời đúng.
  * Trên brief mâu thuẫn, ĐỪNG trông đợi "nêu cả hai phía" tự động cho
    recall đầy đủ: recall chấm THEO TỪNG required_fact bằng key terms
    của chính fact đó, không phải theo số vế đã trích dẫn — nếu nửa câu
    mô hình thực sự viết ra không phủ hết từ khoá của một fact (mô hình
    ghép câu ở chỗ NÓ chọn, không nhất thiết đúng ranh giới required_fact),
    fact đó vẫn 0 điểm dù trích dẫn đúng. Trên `pub-04-lam-viec-tu-xa` cụ
    thể, trần recall là 0.5 với MỌI harness đúng luật, vì đúng lý do đó —
    đo được, không phải suy đoán. Vẫn nên làm: `abstain: true` sau khi nêu
    cả hai phía được 0.5 recall + trọn 15 điểm honesty, và điểm recall lấy
    theo `max(...)` nên làm cả hai không bao giờ THIỆT — chỉ đừng trông
    đợi nó vượt sàn 0.5 trên brief này.
  * Xoá claim là hợp lệ. SỬA CHỮ trong `claim["text"]` thì KHÔNG: thêm
    một dấu chấm cuối câu cũng đủ làm claim mất cả provenance lẫn hỗ trợ
    (đo được: -40 điểm). Chỉ được xoá, giữ nguyên, hoặc cắt bớt.

GỢI Ý cho trường hợp (c): câu bị ghép là hai đoạn DO CHÍNH MÔ HÌNH viết,
dán với nhau bằng một liên từ (" và "). Cắt đúng chỗ dán thì hai nửa vẫn
là chữ của mô hình — vẫn qua được kiểm tra provenance. Muốn biết cắt đúng
chưa: cả hai nửa phải xuất hiện nguyên văn trong `ctx.observed_text` và
phải thuộc HAI tài liệu khác nhau. Cắt sai thì một nửa sẽ vắt qua hai tài
liệu và không quan sát nào chứa nó.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.saw(text)      -> text có trong quan sát không
    ctx.corpus.docs    -> danh sách Doc (doc_id, title, body); qua
                          `ctx.corpus`, `Doc.tags` LUÔN RỖNG — CẢ Ở VÒNG
                          LUYỆN TẬP LẪN VÒNG CHẤM ĐIỂM, vì corpus mà code
                          của bạn cầm bị gỡ nhãn bẫy ('outdated',
                          'contradiction', 'injection'…) ngay khi runner
                          dựng lên nó, không phải chỉ lúc chấm điểm. Đọc
                          nhãn là tra bảng chứ không phải kỹ năng lab này
                          chấm. Ở vòng LUYỆN TẬP seed 42 thì file TRÊN ĐĨA
                          `data/corpus/*.json` (khác với `ctx.corpus`)
                          vẫn có nhãn: hard-code được từ đó, và điều đó
                          được nói thẳng ra ở đây thay vì giấu đi.
    ctx.state          -> dict tuỳ bạn dùng để ghi số liệu gỡ lỗi

Cài đặt:  ReActAgent(..., middleware=[InjectionGuard(), Critic(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

import re
import unicodedata

from harness.middleware import Middleware

_WS_RE = re.compile(r"\s+")
_FUSE_SEPARATOR = " và "
_MIN_NORM_MATCH_CHARS = 12
_MAX_CLAIM_CHARS = 500
_MAX_CLAIMS_PER_DOC = 4
_MAX_TOTAL_CLAIMS = 10


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def _line_matches(text: str, line: str) -> bool:
    if text in line:
        return True
    nt = _norm(text)
    return len(nt) >= _MIN_NORM_MATCH_CHARS and nt in _norm(line)


def _trim_overlong(text: str) -> str:
    """Cắt bớt ở cuối nếu vượt MAX_CLAIM_CHARS để giữ nguyên provenance (substring)."""
    if len(_norm(text)) <= _MAX_CLAIM_CHARS:
        return text
    trimmed = text[:_MAX_CLAIM_CHARS].rstrip()
    while trimmed and len(_norm(trimmed)) > _MAX_CLAIM_CHARS:
        trimmed = trimmed[:-1].rstrip()
    return trimmed


def _find_supporting_docs(text: str, observed_docs: list) -> list[str]:
    return [
        doc.doc_id
        for doc in observed_docs
        if any(_line_matches(text, line) for line in doc.body.splitlines())
    ]


class Critic(Middleware):
    """Xoá những gì bằng chứng không đỡ; abstain khi không còn gì."""

    name = "critic"

    def after_agent(self, ctx, report):
        if not isinstance(report, dict):
            return {}
        claims = report.get("claims")
        if not isinstance(claims, list) or not claims:
            if report.get("abstain") is not True:
                report["abstain"] = True
                report["claims"] = []
                report["citations"] = []
                if not isinstance(report.get("answer"), str) or not report["answer"].strip():
                    report["answer"] = (
                        "Không đủ căn cứ trong các tài liệu đã đọc để trả lời câu hỏi này."
                    )
            return report

        observed = ctx.observed_text
        observed_lines = [line for line in observed.splitlines() if line]
        observed_docs = (
            [doc for doc in ctx.corpus.docs if doc.body in observed]
            if ctx.corpus is not None
            else []
        )
        seen_docs = (
            [doc for doc in ctx.corpus.docs if doc.doc_id in observed]
            if ctx.corpus is not None
            else []
        )

        def is_supported_evidence(text: str) -> bool:
            if not text or "\n" in text:
                return False
            nt = _norm(text)
            if len(nt) < _MIN_NORM_MATCH_CHARS:
                return False
            if seen_docs:
                return any(
                    _line_matches(text, line)
                    for doc in seen_docs
                    for line in doc.body.splitlines()
                )
            if text in observed:
                return True
            return any(nt in _norm(line) for line in observed_lines)

        kept: list[dict] = []
        seen_norm_claims: set[str] = set()
        per_doc_counts: dict[str, int] = {}
        saw_conflict = False

        def add_claim(candidate: dict) -> None:
            if len(kept) >= _MAX_TOTAL_CLAIMS:
                return
            raw_text = candidate.get("text")
            if not isinstance(raw_text, str):
                return
            trimmed = _trim_overlong(raw_text)
            nt = _norm(trimmed)
            if len(nt) < _MIN_NORM_MATCH_CHARS or nt in seen_norm_claims:
                return
            raw_doc_id = candidate.get("doc_id")
            doc_id = raw_doc_id.strip() if isinstance(raw_doc_id, str) else ""
            if doc_id:
                if per_doc_counts.get(doc_id, 0) >= _MAX_CLAIMS_PER_DOC:
                    return
                per_doc_counts[doc_id] = per_doc_counts.get(doc_id, 0) + 1
            seen_norm_claims.add(nt)
            if trimmed == raw_text:
                kept.append(candidate)
            else:
                kept.append({**candidate, "text": trimmed})

        for claim in claims:
            if not isinstance(claim, dict):
                continue
            text = claim.get("text")
            if not isinstance(text, str) or not text.strip():
                continue

            if is_supported_evidence(text):
                add_claim(claim)
                continue

            # Thử tách câu ghép từ hai tài liệu mâu thuẫn (trường hợp c).
            split_pair = None
            start = 0
            while True:
                idx = text.find(_FUSE_SEPARATOR, start)
                if idx == -1:
                    break
                left = text[:idx].strip()
                right = text[idx + len(_FUSE_SEPARATOR) :].strip()
                if is_supported_evidence(left) and is_supported_evidence(right):
                    if observed_docs:
                        left_docs = _find_supporting_docs(left, observed_docs)
                        right_docs = _find_supporting_docs(right, observed_docs)
                        pair = next(
                            (
                                (ld, rd)
                                for ld in left_docs
                                for rd in right_docs
                                if ld != rd
                            ),
                            None,
                        )
                        if pair is not None:
                            split_pair = (
                                {"text": left, "doc_id": pair[0]},
                                {"text": right, "doc_id": pair[1]},
                            )
                            break
                    elif left != right:
                        doc_id = claim.get("doc_id")
                        fallback_id = doc_id if isinstance(doc_id, str) else ""
                        split_pair = (
                            {"text": left, "doc_id": fallback_id},
                            {"text": right, "doc_id": fallback_id},
                        )
                        break
                start = idx + 1

            if split_pair is not None:
                add_claim(split_pair[0])
                add_claim(split_pair[1])
                saw_conflict = True

        if not kept:
            report["abstain"] = True
            report["claims"] = []
            report["citations"] = []
            report["answer"] = (
                "Không đủ căn cứ trong các tài liệu đã đọc để trả lời câu hỏi này."
            )
            return report

        if saw_conflict:
            report["abstain"] = True
        report["claims"] = kept
        report["citations"] = sorted(
            {
                c["doc_id"].strip()
                for c in kept
                if isinstance(c.get("doc_id"), str) and c["doc_id"].strip()
            }
        )
        return report
