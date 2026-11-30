"""Recall-grid task generators: eight structured retrieval task types with hard negatives.

Ported from kuraneko1/qsa-indexer-forge scripts/recall_grid/recall_grid.py at pinned commit
9eb7192828ebc6234a892d718fc775b3df648596 (Apache-2.0, see docs/qsa_long_context_distillation.md).

HHSA adaptations (kept deliberately small and recorded in docs):
- questions/instructions carry both English and Japanese templates; record formats stay ASCII
  so grading is language-neutral and identical keys/values work in either language;
- evidence is never embedded as token positions here: the generator emits character spans
  (half-open) on the final document string, and per-host tokenizers convert them later.

Every lookup item has a decoy record whose key differs by exactly one character.
"""

from __future__ import annotations

import random
import re

TYPES = ["guid", "pointer", "ingredients", "quantities", "revision", "join", "code", "binding"]
TNAME = {
    "guid": "GUID lookup",
    "pointer": "Pointer chain",
    "ingredients": "Recipe ingredients",
    "quantities": "Recipe quantities",
    "revision": "Latest revision",
    "join": "Table join",
    "code": "Code trace",
    "binding": "Bindings",
}
NBIN, REPS, DENSITY, OVERHEAD = 10, 3, 0.15, 400
VOCAB = (
    "flour sugar butter cinnamon eggplant honey ginger garlic onion carrot celery lentil rice barley almond walnut raisin date fig "
    "apricot lemon lime mango coconut vanilla nutmeg clove cardamom saffron paprika cumin turmeric fennel basil thyme rosemary sage "
    "mint parsley dill chive leek shallot spinach kale cabbage beet turnip"
).split()
VSET = set(VOCAB)
HEX = "0123456789abcdef"

FMT_EN = {
    "guid": "the value only",
    "pointer": "the value only",
    "ingredients": "ingredient names separated by commas",
    "quantities": "ingredient=amount pairs separated by commas",
    "revision": "the value, or null",
    "join": "the final value only",
    "code": "the returned string, without quotes",
    "binding": "the host, or null",
}
FMT_JA = {
    "guid": "値のみ",
    "pointer": "値のみ",
    "ingredients": "材料名をカンマ区切りで",
    "quantities": "材料=分量 の組をカンマ区切りで",
    "revision": "値、または null",
    "join": "最終の値のみ",
    "code": "返される文字列を引用符なしで",
    "binding": "ホスト、または null",
}
FMT = {"en": FMT_EN, "ja": FMT_JA}

INSTR_EN = "If it helps, work it out in a few short lines first. Then end with one line of the form: ANSWER: <{}>"
INSTR_JA = "必要なら最初に短く考えを整理してください。その後、次の形式の1行で終えてください: ANSWER: <{}>"
INSTR = {"en": INSTR_EN, "ja": INSTR_JA}

SYSTEM_EN = "You answer questions about the attached document, which has data records mixed into it. Use only what the records say."
SYSTEM_JA = "添付の文書に関する質問に答えてください。文書にはデータレコードが混ざっています。レコードに書かれた内容だけを使ってください。"
SYSTEM = {"en": SYSTEM_EN, "ja": SYSTEM_JA}

QUESTION_PREFIX = {"en": "Question: ", "ja": "質問: "}


class Keys:
    """Collision-free random hex key generation plus one-character-off decoys."""

    def __init__(self, rng: random.Random) -> None:
        self.rng, self.used = rng, set()

    def hx(self, n: int) -> str:
        return "".join(self.rng.choice(HEX) for _ in range(n))

    def new(self, prefix: str, n: int) -> str:
        while True:
            k = prefix + self.hx(n)
            if k not in self.used:
                self.used.add(k)
                return k

    def near(self, key: str, last: bool = False) -> str:
        """Same key with one hex character changed in its second half (the last one if last=True)."""
        body = re.search(r"[0-9a-f]+$", key).group(0)
        head = key[: len(key) - len(body)]
        while True:
            p = len(body) - 1 if last else self.rng.randrange(len(body) // 2, len(body))
            k = head + body[:p] + self.rng.choice([c for c in HEX if c != body[p]]) + body[p + 1 :]
            if k not in self.used:
                self.used.add(k)
                return k

    def uuid(self) -> str:
        return "-".join(self.hx(n) for n in (8, 4, 4, 4, 12))


def _question(task: str, lang: str, **kw) -> str:
    """Bilingual question templates; placeholders match the English reference exactly."""
    if lang == "ja":
        templates = {
            "guid": "{key} の値は何ですか？",
            "pointer": "{start} から始めて、next= のリンクを value を持つノードに辿り着くまでたどってください。その値は何ですか？",
            "ingredients": "{root} を作るのに必要な基本材料をすべて挙げてください。使われるサブレシピ（とその先）も展開し、各材料は1回だけ名前を挙げてください。",
            "quantities": "{root} 1バッチに必要な基本材料はそれぞれ何単位ですか？サブレシピを通じて分量を掛け算し、重複する材料は合計してください。",
            "revision": "{key} の現在の値は何ですか？rev 番号が最大のレコードが優先されます。そのレコードが deleted なら答えは null です。",
            "join": "キー {start} から始めてテーブル {t0} で引いてください。得られた値を次のテーブルのキーとして、この順で使います: {tables}。最後のテーブルの値は何ですか？",
            "code": "{start}() を呼び出すとどの文字列が返りますか？",
            "binding": "{asset} はどのホストにバインドされていますか？この asset id と完全一致し、verified とマークされたレコードだけを数えてください。なければ答えは null です。",
        }
        t = templates[task]
        if task == "join":
            return t.format(t0=kw["tables"][0], tables="、".join(kw["tables"]), start=kw["start"])
        return t.format(**kw)
    templates = {
        "guid": "What is the value of {key}?",
        "pointer": "Start at {start} and follow the next= links until you reach a node that has a value. What is that value?",
        "ingredients": "List every base ingredient needed to make {root}, expanding the sub-recipes it uses (and theirs). Name each ingredient once.",
        "quantities": "How many units of each base ingredient does one batch of {root} need in total? Multiply amounts through the sub-recipes and add up repeated ingredients.",
        "revision": "What is the current value of {key}? The record with the highest rev number wins; if that record says deleted, the answer is null.",
        "join": "Start with key {start} and look it up in table {t0}. Use each value you get as the key in the next table, in this order: {tables}. What is the value from the last table?",
        "code": "What string does calling {start}() return?",
        "binding": "Which host is {asset} bound to? Count only records for exactly this asset id that are marked verified. If there is none, the answer is null.",
    }
    t = templates[task]
    if task == "join":
        return t.format(t0=kw["tables"][0], tables=", ".join(kw["tables"]), start=kw["start"])
    return t.format(**kw)


def make_item(t: str, b: int, r: int, rng: random.Random, K: Keys, lang: str = "en") -> dict:
    """One lookup item: planted records, one-character-off decoys, question and exact answer.

    `blocks` are the evidence records the answer depends on; `decoys` are hard negatives.
    Every item sits in depth bin `b` (0..NBIN-1), replicate `r` (0..REPS-1).
    """
    idx = b * REPS + r
    it = {"id": f"{t}-b{b}-r{r}", "type": t, "bin": b, "rep": r, "fmt": FMT[lang][t], "blocks": [], "decoys": []}
    if t == "guid":
        key, val = K.new("node_", 12), K.uuid()
        it["blocks"] = [f"[node] {key} value={val}"]
        it["decoys"] = [f"[node] {K.near(key)} value={K.uuid()}"]
        it.update(case="lookup", q=_question("guid", lang, key=key), want=val, args={"start": key})
    elif t == "pointer":
        h = 2 + idx % 3
        nodes = [K.new("node_", 12) for _ in range(h)]
        val = K.uuid()
        it["blocks"] = [f"[node] {nodes[i]} next={nodes[i + 1]}" for i in range(h - 1)] + [f"[node] {nodes[-1]} value={val}"]
        it["decoys"] = [f"[node] {K.near(nodes[1])} value={K.uuid()}"]
        it.update(
            case=f"{h} hops",
            want=val,
            args={"start": nodes[0]},
            q=_question("pointer", lang, start=nodes[0]),
        )
    elif t in ("ingredients", "quantities"):
        deep = idx % 2 == 0
        root, A, B, C = (K.new("rcp_", 6) for _ in range(4))
        n = rng.sample(VOCAB, 7)
        amt = lambda: rng.randint(1, 3)  # noqa: E731
        bat = lambda: rng.randint(1, 2)  # noqa: E731
        comps = {
            root: [(amt(), n[0]), (amt(), n[1]), (bat(), A), (bat(), B)],
            A: [(amt(), n[2]), (amt(), n[3])] + ([(bat(), C)] if deep else [(amt(), n[5])]),
            B: [(amt(), n[4]), (amt(), n[0]), (amt(), n[6])],
        }
        if deep:
            comps[C] = [(amt(), n[5]), (amt(), n[2])]
        tot: dict[str, int] = {}

        def expand(rid, m):
            for a, x in comps[rid]:
                if x in comps:
                    expand(x, m * a)
                else:
                    tot[x] = tot.get(x, 0) + m * a

        expand(root, 1)

        def rec(rid, parts):
            parts = parts[:]
            rng.shuffle(parts)
            return f"[recipe] {rid} = " + " + ".join(
                f"{a} {x}" if x in VSET else f"{a} {'batch' if a == 1 else 'batches'} of {x}" for a, x in parts
            )

        it["blocks"] = [rec(rid, p) for rid, p in comps.items()]
        it["decoys"] = [rec(K.near(A), [(amt(), x) for x in rng.sample([v for v in VOCAB if v not in n], 2)])]
        it["case"] = "deep" if deep else "shallow"
        it["args"] = {"start": root}
        if t == "ingredients":
            it.update(want=sorted(tot), q=_question("ingredients", lang, root=root))
        else:
            it.update(want=dict(sorted(tot.items())), q=_question("quantities", lang, root=root))
    elif t == "revision":
        key = K.new("item_", 8)
        case = ["latest value", "latest deleted", "deleted then restored"][idx % 3]
        revs = sorted(rng.sample(range(1, 40), 3))
        vals = [K.hx(8) for _ in revs]
        dele = {"latest value": -1, "latest deleted": 2, "deleted then restored": 1}[case]
        it["blocks"] = [
            f"[rev] {key} rev {rv} deleted" if i == dele else f"[rev] {key} rev {rv} value={v}"
            for i, (rv, v) in enumerate(zip(revs, vals))
        ]
        it["decoys"] = [f"[rev] {K.near(key)} rev {revs[-1] + rng.randint(1, 9)} value={K.hx(8)}"]
        it.update(
            case=case,
            want=None if dele == 2 else vals[-1],
            args={"start": key},
            q=_question("revision", lang, key=key),
        )
    elif t == "join":
        m = 2 + idx % 3
        ks = [K.new("k_", 6) for _ in range(m + 1)]
        tabs = [K.new("tbl_", 5) for _ in range(m)]
        for j in range(m):
            rows = [(ks[j], ks[j + 1]), (K.near(ks[j]), K.new("k_", 6))]
            if j >= 1:
                rows.append((ks[j - 1], K.new("k_", 6)))  # the previous key, in the wrong table
            while len(rows) < 5:
                rows.append((K.new("k_", 6), K.new("k_", 6)))
            rng.shuffle(rows)
            it["blocks"].append(f"[table {tabs[j]}] key -> value\n" + "\n".join(f"{a} -> {v}" for a, v in rows))
        it.update(
            case=f"{m} tables",
            want=ks[m],
            args={"start": ks[0], "tables": tabs},
            q=_question("join", lang, start=ks[0], tables=tabs),
        )
    elif t == "code":
        d = 1 + idx % 3
        fs = [K.new("f_", 8) for _ in range(d)]
        lit = K.hx(8)
        for i, f in enumerate(fs):
            if i < d - 1:
                style, call = rng.choice(["direct", "var", "dict"]), f"{fs[i + 1]}()"
                body = {
                    "direct": f"    return {call}",
                    "var": f"    result = {call}\n    return result",
                    "dict": f"    options = {{'primary': {call}, 'fallback': '{K.hx(8)}'}}\n    return options['primary']",
                }[style]
            else:
                body = rng.choice(
                    [
                        f"    return '{lit}'",
                        f"    options = {{'primary': '{lit}', 'fallback': '{K.hx(8)}'}}\n    return options['primary']",
                    ]
                )
            it["blocks"].append(f"def {f}():\n{body}")
        it["decoys"] = [f"def {K.near(fs[0])}():\n    return '{K.hx(8)}'"]
        it.update(case=f"depth {d}", want=lit, args={"start": fs[0]}, q=_question("code", lang, start=fs[0]))
    elif t == "binding":
        case = ["verified", "verified + wrong key", "unverified only", "wrong key only"][idx % 4]
        a = K.new("asset_", 12)
        na = K.near(a, last=True)
        h1, h2 = K.new("host-", 6), K.new("host-", 6)
        recs = {
            "verified": [(a, h1, "verified"), (a, h2, "unverified")],
            "verified + wrong key": [(a, h1, "verified"), (na, h2, "verified")],
            "unverified only": [(a, h1, "unverified"), (na, h2, "verified")],
            "wrong key only": [(na, h1, "verified")],
        }[case]
        it["blocks"] = [f"[binding] {x} -> {h} ({v})" for x, h, v in recs]
        it.update(
            case=case,
            want=h1 if case.startswith("verified") else None,
            args={"start": a},
            q=_question("binding", lang, asset=a),
        )
    return it


def background(n: int, rng: random.Random, K: Keys) -> str:
    """An unrelated record of one of the planted kinds (cycling through them), never asked about."""
    k = n % 7
    if k == 0:
        return f"[node] {K.new('node_', 12)} value={K.uuid()}"
    if k == 1:
        return f"[node] {K.new('node_', 12)} next={K.new('node_', 12)}"
    if k == 2:
        return f"[recipe] {K.new('rcp_', 6)} = " + " + ".join(f"{rng.randint(1, 3)} {x}" for x in rng.sample(VOCAB, rng.randint(2, 4)))
    if k == 3:
        return f"[rev] {K.new('item_', 8)} rev {rng.randint(1, 40)} " + (f"value={K.hx(8)}" if rng.random() < 0.8 else "deleted")
    if k == 4:
        return f"[table {K.new('tbl_', 5)}] key -> value\n" + "\n".join(
            f"{K.new('k_', 6)} -> {K.new('k_', 6)}" for _ in range(rng.randint(3, 5))
        )
    if k == 5:
        return f"def {K.new('f_', 8)}():\n    return '{K.hx(8)}'"
    return f"[binding] {K.new('asset_', 12)} -> {K.new('host-', 6)} ({rng.choice(['verified', 'unverified'])})"
