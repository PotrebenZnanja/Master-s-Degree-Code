"""koncepti_sah.py — koncepti, ki jih ekspert uvede v zanki ABML (faza 2, Kuznetsov).

Vsak koncept je funkcija f(q, c) nad zapisoma obeh študij para in vrne bool ali število.
Biti mora izračunljiva za POLJUBEN par (tudi za preizkusne pare in za pare iz HHdbVI).

Zapis študije r:
  r["doc"]  kompakten dokument (fam, spec, start, pos, uci, fen)
  r["pgn"]  fen, uci, result, white, date — glavna linija iz kuznetsov_450.pgn
  r["no"], r["mesto"], r["label"]

Ob konceptu se zapišeta ekspertova razlaga DOBESEDNO in iteracija, v kateri je nastal.
Koncept, ki je nastal iz parov, ki jih pojasnjuje, je naknadni (post hoc), dokler ga ne potrdi
preizkusna množica.
"""
import chess

KONCEPTI: dict = {}


def koncept(ime: str, razlaga: str, iteracija: int):
    def deco(fn):
        KONCEPTI[ime] = {"fn": fn, "razlaga": razlaga, "iteracija": iteracija}
        return fn
    return deco


# ------------------------------------------------------------------ skupna pomoč

def _resevalec(result: str) -> bool:
    """Konvencija HHdb: reševalec je beli, razen pri 0-1."""
    return chess.BLACK if result == "0-1" else chess.WHITE


def _odigraj(p: dict) -> dict:
    """Odigra glavno linijo iz izvoza. Vrne: ali se končni položaj ponovi in kje se je prvič pojavil,
    poteze reševalca (indeks polpoteze, šah?, koliko nasprotnikovih figur razen kralja napada
    premaknjena figura, ali je v nastalem položaju latentno nabodalo) in promocije po straneh."""
    b = chess.Board(p["fen"])
    solver = _resevalec(p["result"])
    key = lambda: (b.board_fen(), b.turn, b.castling_rights, b.ep_square)
    keys = [key()]
    poteze, promo = [], {"resevalec": [], "branilec": []}
    for i, u in enumerate(p["uci"]):
        mv = chess.Move.from_uci(u)
        mover = b.turn
        vzeta = b.piece_at(mv.to_square)
        if mv.promotion:
            promo["resevalec" if mover == solver else "branilec"].append(chess.piece_symbol(mv.promotion).upper())
        b.push(mv)
        keys.append(key())
        if mover == solver:
            napadene = sum(1 for s in b.attacks(mv.to_square)
                           if b.piece_at(s) and b.piece_at(s).color != solver
                           and b.piece_at(s).piece_type != chess.KING)
            poteze.append({"ply": i + 1, "sah": b.is_check(), "napada": napadene,
                           "jemlje_tezko": bool(vzeta and vzeta.piece_type in (chess.ROOK, chess.QUEEN)),
                           "nabodalo": _latentno_nabodalo_v(b, solver)})
    ponovitev = keys[-1] in keys[:-1]
    return {"ponovitev": ponovitev, "prva_pojavitev": keys.index(keys[-1]) if ponovitev else None,
            "poteze": poteze, "promo": promo}


def _med(a: int, b: int) -> list:
    return list(chess.SquareSet(chess.between(a, b)))


def _latentno_nabodalo_v(board: "chess.Board", solver: bool) -> bool:
    """Latentno nabodalo (latent skewer) v danem položaju — iteracija 1, D3 (a)–(c):
    branilčev kralj stoji strogo med dvema branilčevima težkima figurama (trdnjava ali dama) na isti
    liniji ali vrsti, med njima ni drugih figur; ena od njiju VISI (napada jo reševalec, branilec je
    ne brani); reševalčeva TRDNJAVA lahko po prosti poti stopi na prazno polje strogo med kraljem in
    visečo figuro (od tam bi dala šah, ko viseča figura zapusti linijo)."""
    dfn = not solver
    ksq = board.king(dfn)
    if ksq is None:
        return False
    tezke = [s for s in chess.SquareSet(board.occupied_co[dfn])
             if board.piece_type_at(s) in (chess.ROOK, chess.QUEEN)]
    for i, a in enumerate(tezke):
        for b in tezke[i + 1:]:
            linija = chess.square_file(a) == chess.square_file(b) == chess.square_file(ksq)
            vrsta = chess.square_rank(a) == chess.square_rank(b) == chess.square_rank(ksq)
            if not (linija or vrsta) or ksq not in _med(a, b):
                continue
            if any(board.piece_at(s) for s in _med(a, b) if s != ksq):
                continue
            for h in (a, b):
                if not board.is_attacked_by(solver, h) or board.is_attacked_by(dfn, h):
                    continue
                for r in chess.SquareSet(board.occupied_co[solver]):
                    if board.piece_type_at(r) != chess.ROOK:
                        continue
                    for t in _med(ksq, h):
                        if board.piece_at(t):
                            continue
                        ista = chess.square_file(r) == chess.square_file(t) or chess.square_rank(r) == chess.square_rank(t)
                        if ista and all(board.piece_at(s) is None for s in _med(r, t)):
                            return True
    return False


# ------------------------------------------------------------------ iteracija 1 · par No79_69323__No22_53744

# Ekspertove besede dobesedno (sporočilo z razlago para in odgovori na vprašanja Q1–Q5).
RAZLAGA_IT1 = """These studies are different.

The reasons:

* the mechanism of drawing:
   * 69323: perpetual check - in the final position, black king cannot escape checks without losing one of the rooks (and then it is a draw)
   * 53744: black pieces are "overloaded" - they are under constant attack by white king and rook, Black can't avoid repeating moves without losing one piece (and then it is a draw)
* different sets of pieces: R vs. RR (69323), R vs. RBN (53744)
* 69323 required underpromotion (7.c8N+!) and 53744 did not (the pawn even didn't promote at all)"""

POJASNILA_IT1 = """Q1: I agree with b) - the fact that "11.Rd3 is not a check" is what makes this study beautiful and difficult to solve (which are both properties of successful studies)

Q2:

* "overloaded" is how it feels to me - it means that one piece have two or more defensive duties; here is even a bit more complex, because it's the black rook that has to defend the bishop, and then the knight has to defend the rook; as an attribute, this may be difficult to program
* however, an attribute may grasp how this being overloaded *manifests* in the moves played
* So "The line ends in repetition, none of White's last 4 moves gives check, and each of them attacks at least one black piece other than the king" is really a good description
* my definition is the looser "constant attacks on Black's pieces" - this seems a good definition to me
* "Also: do the black checks in the cycle (Ra8+, Rb8+) belong to the pattern, or are they incidental?" - they are quite accidental, Black tries to temporarily sacrifice the rook and gain it back with a double attack, but White simply doesn't take the "free" rook and keeps attacking pieces

Q3:

* "Does the mechanism apply only to drawn studies?" - yes, as perpetual check and repetition of moves at the end of the study are the property of drawn studies
* in principle, won studies could have *avoiding* repetition of moves, but that must be settled before the end of the study ... so the drawing mechanism is associated with the end of the study

Q4:

* the defender's piece set differs (R+R vs. R+B+N) ... it's not (R+R vs. R+R) or (R+B+N vs. R+B+N)

Q5:

* actually I stated two reasons: "underpromotion in exactly one of the two studies" or "a promotion in one and none in the other" (which is the same as "promotion in exactly one of the two studies"); the "underpromotion in exactly one of the two studies" is the stronger reason (underpromotions are especially memorable), so I would keep only this one"""

POJASNILA_IT1_B = """Q6: so far I would say the *moved piece* - I would have to see counterexamples to extend the mechanism

Q7: I meant by either side"""

POJASNILA_IT1_C = """D1 Perpetual check on the cycle: V3 (checks must make up at least half of the cycle)

D2 defender_piece_set_enako in the argument for 366: drop - I agree, this was a property of that pair, but not a strong argument

D3 Is my definition of your pattern correct? I think so. Let's check each condidtion:
* (a) "hanging" = attacked and undefended? - Yes
* (b) only file or rank, not diagonal? - Yes (only file or rank)
* (c) only a rook gives the check, or also a queen? - Yes (only a rook gives the check)
* (d) look after any of the solver's last 4 moves (works even if the repetition isn't shown) or only inside the cycle? On the 450 both give the same result. - I would go for a broader version (I guess it's this one: "look after any of the solver's last 4 moves (works even if the repetition isn't shown)")
* (e) a name, for example latent skewer? - Yes, if this name is available, it works for me.

The expert only explains one counter example at the time. This is because arguments to the first counter example may solve (some of) the next ones as well."""

POJASNILA_IT1_D = """One note: I'm not sure whether to update the existing perpetual check attribute or add a new one.

* Q-B1 · Which pieces? Is "perpetual check, or the defender loses a heavy piece" a general form of the perpetual-check mechanism, whatever pieces give the checks (E1)?

Yes, this is a general form of the perpetual-check mechanism, whatever pieces give the checks.

* Q-B2 · Parameters. "At least 3 consecutive checks" and "the heavy piece is won within the solver's next 2 moves": OK as defaults?

Yes. I guess this implies a new perpetual check attribute.

* Q-B3 · Knights side by side. You're not sure it's necessary. I'd leave it out (default), unless you want it as a condition.

I agree. I'm not sure without seeing more examples. So leave it out - it's better to start with more broad arguments, until counter-examples prove them to be too broad.

* Q-B4 · Same mechanism or a subtype? Is a perpetual check by knights the same mechanism as one by a rook (for example 69323 vs. 60682)?

I would say it's different. This one will result in a double attack and that one in a skewer. That's why we also called it "latent skewer". Or do you have anything else in mind?"""

MEHANIZMA = ("vecni_sah", "napadi_na_figure")


def _vrsta_sahov_nato_tezka(poteze: list, najmanj: int = 3, v_potezah: int = 2) -> bool:
    """Q-B1, Q-B2: niz vsaj `najmanj` zaporednih potez reševalca s šahom (s katero koli figuro), po
    katerem reševalec v naslednjih `v_potezah` svojih potezah vzame branilčevo težko figuro."""
    k = 0
    while k < len(poteze):
        if not poteze[k]["sah"]:
            k += 1
            continue
        z = k
        while k < len(poteze) and poteze[k]["sah"]:
            k += 1
        if k - z >= najmanj and any(x["jemlje_tezko"] for x in poteze[k:k + v_potezah]):
            return True
    return False


def _napadi_na_figure(o: dict) -> bool:
    """Q2, Q6: nobena od zadnjih 4 potez reševalca ne da šaha in po vsaki premaknjena figura napade
    vsaj eno branilčevo figuro razen kralja."""
    zadnje = o["poteze"][-4:]
    return len(zadnje) >= 4 and all(not x["sah"] for x in zadnje) and all(x["napada"] >= 1 for x in zadnje)


# Različice so APPEND-ONLY: obstoječe se ne spreminjajo, nova različica dobi novo ime.
# Korak A0 iteracije 1 je uporabil v1, korak A1 v2, korak A2 v3 (studies_abml_iteration_01.md).

def mehanizem_remija_v1(p: dict) -> str:
    """v1 (iteracija 1, korak A0; Q1 b): večni šah = ponovitev in vsaj 3 od zadnjih 4 potez
    reševalca dajo šah. Manj kot 4 poteze reševalca pri ponovitvi -> drugo_ponavljanje."""
    if p["result"] != "1/2-1/2":
        return "ni_remi"
    o = _odigraj(p)
    if not o["ponovitev"]:
        return "remi_brez_ponavljanja"
    zadnje = o["poteze"][-4:]
    if len(zadnje) < 4:
        return "drugo_ponavljanje"
    if sum(x["sah"] for x in zadnje) >= 3:
        return "vecni_sah"
    if _napadi_na_figure(o):
        return "napadi_na_figure"
    return "drugo_ponavljanje"


def mehanizem_remija_v2(p: dict) -> str:
    """v2 (iteracija 1, korak A1; D1 = V3): večni šah = ponovitev in vsaj POLOVICA potez reševalca
    v ciklu (od prve pojavitve končnega položaja do konca) da šah."""
    if p["result"] != "1/2-1/2":
        return "ni_remi"
    o = _odigraj(p)
    if not o["ponovitev"]:
        return "remi_brez_ponavljanja"
    cikel = [x for x in o["poteze"] if x["ply"] > o["prva_pojavitev"]]
    if cikel and 2 * sum(x["sah"] for x in cikel) >= len(cikel):
        return "vecni_sah"
    if _napadi_na_figure(o):
        return "napadi_na_figure"
    return "drugo_ponavljanje"


def mehanizem_remija_v3(p: dict) -> str:
    """v3 (iteracija 1, korak A2; Q-B1–Q-B3): kot v2, poleg tega je večni šah tudi »niz vsaj 3
    zaporednih šahov reševalca, po katerem reševalec v naslednjih 2 potezah vzame branilčevo težko
    figuro« (večni šah ali izguba težke figure), s katero koli figuro. Podvrste (dvojni napad /
    nabodalo) niso vgrajene (Q-B4: ena kategorija)."""
    if p["result"] != "1/2-1/2":
        return "ni_remi"
    o = _odigraj(p)
    if o["ponovitev"]:
        cikel = [x for x in o["poteze"] if x["ply"] > o["prva_pojavitev"]]
        if cikel and 2 * sum(x["sah"] for x in cikel) >= len(cikel):
            return "vecni_sah"
    if _vrsta_sahov_nato_tezka(o["poteze"]):
        return "vecni_sah"
    if not o["ponovitev"]:
        return "remi_brez_ponavljanja"
    if _napadi_na_figure(o):
        return "napadi_na_figure"
    return "drugo_ponavljanje"


mehanizem_remija = mehanizem_remija_v3          # trenutna različica


def _razlicen(mq: str, mc: str) -> bool:
    return ("ni_remi" not in (mq, mc)) and mq != mc and (mq in MEHANIZMA or mc in MEHANIZMA)


@koncept("razlicen_mehanizem_remija_v1", razlaga=RAZLAGA_IT1 + "\n\n" + POJASNILA_IT1 + "\n\n" + POJASNILA_IT1_B, iteracija=1)
def razlicen_mehanizem_remija_v1(q, c):
    """Obe študiji sta remi, mehanizma se razlikujeta, vsaj eden je večni šah ali napadi na figure
    (mehanizem v1). Korak A0."""
    return _razlicen(mehanizem_remija_v1(q["pgn"]), mehanizem_remija_v1(c["pgn"]))


@koncept("razlicen_mehanizem_remija_v2", razlaga=RAZLAGA_IT1 + "\n\n" + POJASNILA_IT1 + "\n\n" + POJASNILA_IT1_B + "\n\n" + POJASNILA_IT1_C, iteracija=1)
def razlicen_mehanizem_remija_v2(q, c):
    """Kot v1, z mehanizmom v2 (večni šah na ciklu). Korak A1."""
    return _razlicen(mehanizem_remija_v2(q["pgn"]), mehanizem_remija_v2(c["pgn"]))


@koncept("razlicen_mehanizem_remija_v3", razlaga=RAZLAGA_IT1 + "\n\n" + POJASNILA_IT1 + "\n\n" + POJASNILA_IT1_B + "\n\n" + POJASNILA_IT1_C + "\n\n" + POJASNILA_IT1_D, iteracija=1)
def razlicen_mehanizem_remija_v3(q, c):
    """Kot v1, z mehanizmom v3 (večni šah na ciklu ali niz šahov z izgubo težke figure). Korak A2."""
    return _razlicen(mehanizem_remija_v3(q["pgn"]), mehanizem_remija_v3(c["pgn"]))


# trenutna različica pod stalnim imenom (tako jo pozna stanje zanke)
KONCEPTI["razlicen_mehanizem_remija"] = dict(KONCEPTI["razlicen_mehanizem_remija_v3"])
razlicen_mehanizem_remija = razlicen_mehanizem_remija_v3


@koncept("podpromocija_samo_ena", razlaga=RAZLAGA_IT1 + "\n\n" + POJASNILA_IT1 + "\n\n" + POJASNILA_IT1_B, iteracija=1)
def podpromocija_samo_ena(q, c):
    """Natanko ena od študij ima v glavni liniji podpromocijo (promocija v figuro, ki ni dama),
    katere koli strani (Q5, Q7). Enako kot zastavica aplikacije `underpromotion`."""
    u = lambda r: any(x != "Q" for x in (lambda o: o["promo"]["resevalec"] + o["promo"]["branilec"])(_odigraj(r["pgn"])))
    return u(q) != u(c)


def latentno_nabodalo(p: dict) -> bool:
    """Latentno nabodalo po kateri koli od zadnjih 4 potez reševalca (D3 d; deluje tudi, če
    ponovitev v glavni liniji ni prikazana). POST HOC: najdeno iz para 69323–41909, ki ga pojasnjuje;
    med 450 študijami ga imata samo ti dve."""
    return any(x["nabodalo"] for x in _odigraj(p)["poteze"][-4:])


@koncept("latentno_nabodalo_oba", razlaga=POJASNILA_IT1_C, iteracija=1)
def latentno_nabodalo_oba(q, c):
    """Obe študiji imata latentno nabodalo po kateri koli od zadnjih 4 potez reševalca."""
    return latentno_nabodalo(q["pgn"]) and latentno_nabodalo(c["pgn"])


# ------------------------------------------------------------------ iteracija 2 · par No79_69323__No124_25465

# Ekspertove besede dobesedno (razlaga kritičnega primera).
RAZLAGA_IT2 = """These studies are different.

The reasons:

* 25465 has a desperado rook (several consecutive sacrifices and they cannot be accepted)

* the mechanism of drawing:
   * 69323: perpetual check - in the final position, black king cannot escape checks without losing one of the rooks (and then it is a draw)
   * 25465: fortress - the final position is a theoretical draw R+P vs. Q



For the fortress mechanism in the final position, perhaps we can be practical and look how it manifests:

* the result is a draw (so it's judged to be a draw and this is the objective result)
* one side has a big material advantage (such as queen vs. rook)
* there is no stalemate and no repetition of moves"""

# Ekspertovi odgovori na vprašanja D1–D4, Q1–Q3, dobesedno.
POJASNILA_IT2 = """* D1 Desperado definition

consecutive solver moves, each an offer by the same piece, none accepted (c)

Indeed: “Cannot be accepted” is coded by its manifestation: the defender never captures. 

Expression "cannot be accepted” was meant as: there is a legal capture (hence the name "desperado"), but it doesn't lead to a desired outcome. So the sacrifice is not accepted.

* D2 “Several”

>=2 - two consecutive sacrifices of the same piece, none of them accepted, can already be perceived as desperado

* D3 Piece

rook only - we can call it desperado rook in the attribute name

* D4 Side

any side - sometimes it may not work as a perpetual check, the rook can be captured later (but it's still a "desperado" rook)

* Q1 material

(a) defender ahead by ≥ 3 in material when counting pieces only - I meant the defender side (Black)

* Q2 Precedence

Yes

* Q3 Domain

"the fortress is a named mechanism" - how is it defined?
we can perhaps introduce another type of fortress"""


# Ekspertovi odgovori (poimenovanje utrdbe, Q3, šah pri ponudbi), dobesedno.
POJASNILA_IT2_B = """"trdnjava_koncnicna" is wrong, Slovenian expression for fortress je "utrdba". I just don't know why do you introduce Slovenian attribute names at all - but OK. Please correct this one to "utrdba". So we have one "fortress" or "utrdba" definition, right? We defined it for the first time today.

I agree with F2. It's a different drawing mechanism.

"must an offer be a check?" - you mean with desperado rook? yes"""


def _desperado_trdnjava_niz(p: dict, stran: bool) -> int:
    """Najdaljši niz zaporednih ponudb ISTE trdnjave strani `stran` (D1 c, D3, D4).

    Ponudba = poteza strani `stran`, po kateri trdnjava (sledena po identiteti, tudi po promociji ali
    rokadi) da šah in jo nasprotnik lahko zakonito vzame. Nesprejeta = nasprotnik v odgovor ne vzame
    na tistem polju. Niz prekine vsaka druga poteza strani `stran` in vsako sprejetje. Ponudba na koncu
    glavne linije šteje kot nesprejeta. Kasnejše jemanje trdnjave niza ne razveljavi (D4).
    Ponudba mora biti šah (POJASNILA_IT2_B; tako tudi slovar: figura, ki se večkrat ponudi s šahom)."""
    b = chess.Board(p["fen"])
    sled = {}
    for sq in chess.SquareSet(b.occupied_co[stran]):
        if b.piece_type_at(sq) != chess.KING:
            sled[sq] = len(sled)
    niz = {}
    najdaljsi = 0
    odprta = None                                   # (id, polje) ponudbe, na katero še ni odgovora
    for u in p["uci"]:
        mv = chess.Move.from_uci(u)
        if b.turn != stran:
            if odprta is not None:
                i, sq = odprta
                if mv.to_square == sq:
                    niz[i] = 0                      # sprejeta
                else:
                    niz[i] = niz.get(i, 0) + 1      # nesprejeta
                    najdaljsi = max(najdaljsi, niz[i])
                odprta = None
            sled.pop(mv.to_square, None)
            b.push(mv)
            continue
        rokada = b.is_castling(mv)
        if rokada:
            vrsta = chess.square_rank(mv.from_square)
            kratka = chess.square_file(mv.to_square) > chess.square_file(mv.from_square)
            r_od, r_do = chess.square(7 if kratka else 0, vrsta), chess.square(5 if kratka else 3, vrsta)
        b.push(mv)
        if rokada:
            premaknjena, polje = sled.pop(r_od, None), r_do
        else:
            premaknjena, polje = sled.pop(mv.from_square, None), mv.to_square
        if premaknjena is not None:
            sled[polje] = premaknjena
        ponudba = (premaknjena is not None and b.piece_type_at(polje) == chess.ROOK and b.is_check()
                   and any(x.to_square == polje for x in b.legal_moves))
        for i in list(niz):
            if not (ponudba and i == premaknjena):
                niz[i] = 0
        if ponudba:
            niz.setdefault(premaknjena, 0)
            odprta = (premaknjena, polje)
    if odprta is not None:
        najdaljsi = max(najdaljsi, niz.get(odprta[0], 0) + 1)
    return najdaljsi


def desperado_trdnjava(p: dict, najmanj: int = 2) -> bool:
    """Desperado trdnjava katere koli strani: vsaj `najmanj` zaporednih nesprejetih ponudb iste
    trdnjave (D2: 2). POST HOC: definicija je nastala ob 25465, ki jo pojasnjuje."""
    return any(_desperado_trdnjava_niz(p, s) >= najmanj for s in (chess.WHITE, chess.BLACK))


@koncept("desperado_trdnjava_samo_ena_v1", razlaga=RAZLAGA_IT2 + "\n\n" + POJASNILA_IT2 + "\n\n" + POJASNILA_IT2_B, iteracija=2)
def desperado_trdnjava_samo_ena_v1(q, c):
    """Natanko ena od študij ima desperado trdnjavo (katere koli strani). Iteracija 2, korak A0."""
    return desperado_trdnjava(q["pgn"]) != desperado_trdnjava(c["pgn"])


KONCEPTI["desperado_trdnjava_samo_ena"] = dict(KONCEPTI["desperado_trdnjava_samo_ena_v1"])
desperado_trdnjava_samo_ena = desperado_trdnjava_samo_ena_v1

VREDNOST_FIGUR = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}     # brez kmetov (Q1)


def _figure(b: "chess.Board", stran: bool) -> int:
    return sum(v * len(b.pieces(t, stran)) for t, v in VREDNOST_FIGUR.items())


def _koncni(p: dict) -> "chess.Board":
    b = chess.Board(p["fen"])
    for u in p["uci"]:
        b.push(chess.Move.from_uci(u))
    return b


def mehanizem_remija_v4(p: dict) -> str:
    """v4 (iteracija 2; Q1, Q2): kot v3, poleg tega je utrdba (fortress) remi brez ponavljanja, ki se
    ne konča s patom, v končnem položaju pa ima branilec pri štetju samo figur (S, L 3, T 5, D 9;
    kmetje 0) vsaj 3 več. Večni šah (v3) ima prednost (Q2). Ena sama vrsta utrdbe (prva definicija,
    iteracija 2); nadaljnje vrste kot nove imenovane kategorije v poznejših različicah."""
    m = mehanizem_remija_v3(p)
    if m != "remi_brez_ponavljanja":
        return m
    b = _koncni(p)
    if b.is_stalemate():
        return m
    resevalec = _resevalec(p["result"])
    if _figure(b, not resevalec) - _figure(b, resevalec) >= 3:
        return "utrdba"
    return m


MEHANIZMA_V4 = ("vecni_sah", "napadi_na_figure", "utrdba")


@koncept("razlicen_mehanizem_remija_v4", razlaga=RAZLAGA_IT2 + "\n\n" + POJASNILA_IT2 + "\n\n" + POJASNILA_IT2_B, iteracija=2)
def razlicen_mehanizem_remija_v4(q, c):
    """Obe študiji sta remi, mehanizma (v4) se razlikujeta, vsaj eden je imenovan mehanizem:
    večni šah, napadi na figure ali utrdba (Q3: F2, nov stolpec razlicen_mehanizem_remija_it2)."""
    mq, mc = mehanizem_remija_v4(q["pgn"]), mehanizem_remija_v4(c["pgn"])
    return ("ni_remi" not in (mq, mc)) and mq != mc and (mq in MEHANIZMA_V4 or mc in MEHANIZMA_V4)


# ------------------------------------------------------------------ iteracija 3 · par No67_74394__No105_62748

# Ekspertove besede dobesedno (razlaga kritičnega primera).
RAZLAGA_IT3 = """74394 — Korolkov 1937, 1-0
62748 — Mikhailov, 1955, 1-0

These studies are different.
The reasons:

* 74394 has several underpromotions (62748 has none)
* 62748 has checkmate with two knights and the attacker has no other pieces or pawns"""

# Ekspertove odločitve o možnostih (razlog 1, razlog 2, imena atributov), dobesedno.
POJASNILA_IT3 = """Reason 1: (b)
≥ 2 underpromotions, either side, in one study; none in the other

Reason 2: (a)
exactly one study has the two-knight mate; the other can be anything

I would keep Slovenian names, to avoid any confusion in the middle of ABML procedure - we can change the names at the end of all iterations, not now"""


def _st_podpromocij(p: dict) -> int:
    """Število podpromocij (promocija v figuro, ki ni dama) v glavni liniji, obeh strani."""
    o = _odigraj(p)
    return sum(1 for x in o["promo"]["resevalec"] + o["promo"]["branilec"] if x != "Q")


@koncept("vec_podpromocij_samo_ena_v1", razlaga=RAZLAGA_IT3 + "\n\n" + POJASNILA_IT3, iteracija=3)
def vec_podpromocij_samo_ena_v1(q, c):
    """Ena študija ima v glavni liniji vsaj 2 podpromociji (katere koli strani), druga nobene
    (razlog 1, možnost b). POST HOC: definicija je nastala ob 74394, ki jo pojasnjuje."""
    nq, nc = _st_podpromocij(q["pgn"]), _st_podpromocij(c["pgn"])
    return (nq >= 2 and nc == 0) or (nc >= 2 and nq == 0)


KONCEPTI["vec_podpromocij_samo_ena"] = dict(KONCEPTI["vec_podpromocij_samo_ena_v1"])
vec_podpromocij_samo_ena = vec_podpromocij_samo_ena_v1


def mat_dva_skakaca(p: dict) -> bool:
    """Glavna linija se konča z matom, ki ga da reševalec, in v končnem položaju ima reševalec poleg
    kralja natanko dva skakača, nobene druge figure in nobenega kmeta. Branilčev material je poljuben.
    POST HOC: definicija je nastala ob 62748, ki jo pojasnjuje."""
    b = _koncni(p)
    resevalec = _resevalec(p["result"])
    if not b.is_checkmate() or b.turn == resevalec:
        return False
    figure = sorted(b.piece_type_at(sq) for sq in chess.SquareSet(b.occupied_co[resevalec])
                    if b.piece_type_at(sq) != chess.KING)
    return figure == [chess.KNIGHT, chess.KNIGHT]


@koncept("mat_dva_skakaca_samo_ena_v1", razlaga=RAZLAGA_IT3 + "\n\n" + POJASNILA_IT3, iteracija=3)
def mat_dva_skakaca_samo_ena_v1(q, c):
    """Natanko ena od študij se konča z matom dveh skakačev brez drugega materiala reševalca
    (razlog 2, možnost a); druga je lahko kar koli."""
    return mat_dva_skakaca(q["pgn"]) != mat_dva_skakaca(c["pgn"])


KONCEPTI["mat_dva_skakaca_samo_ena"] = dict(KONCEPTI["mat_dva_skakaca_samo_ena_v1"])
mat_dva_skakaca_samo_ena = mat_dva_skakaca_samo_ena_v1

# Ekspertova razlaga protiprimera No50_79257__No50_46687 (korak A1), dobesedno.
POJASNILA_IT3_A1 = """79257 · Gurvich 1929 · 1-0 · No50 main
46687 · Gogberashvili 1975 · 1-0 · No50 right

Explain why 79257–46687 is similar (while 74394–62748 is not):

* the checkmate is with knights only and there are no pawns or other pieces except knights on the solver side - however, this is also true for the 74394–62748 pair, so I have to strenghten my argument, and therefore
* the checkmate is with knights only and there are no pawns or other pieces except knights on both sides


I'll also explain what makes 79257–46687 different::

* checkmate with two knights (79257) vs. checkmate with three knights (46687)
* in 79257 Black must capture white bishop, alowing a checkmate, while in 46687 there is a unique zugzwang: any of the three black knights that moves allows a checkmate"""

# Ekspertove odločitve v koraku A1 (brez popravka oznake; možnosti a, x, i), dobesedno.
POJASNILA_IT3_A1_B = """"Row 81 stays similar under your ground-truth rule; your reasons against are logged as a graded-scale case, not a relabel." - I agree, we shouldn't relabel, just give arguments...

I agree with all three recommendation: (a), (x), and (i)"""


def mat_samo_skakaci(p: dict) -> bool:
    """Glavna linija se konča z matom, ki ga da reševalec, in v končnem položaju imata obe strani poleg
    kraljev samo skakače (branilec skakače ali nič), nobene druge figure in nobenega kmeta. Definicija
    (i): samo material; vloga reševalčevega kralja se ne preverja. POST HOC: definicija je nastala ob
    protiprimeru No50_79257__No50_46687, ki ga pojasnjuje."""
    b = _koncni(p)
    if not b.is_checkmate() or b.turn == _resevalec(p["result"]):
        return False
    return all(b.piece_type_at(sq) in (chess.KING, chess.KNIGHT) for sq in chess.SquareSet(b.occupied))


@koncept("mat_samo_skakaci_ne_oba_v1",
         razlaga=RAZLAGA_IT3 + "\n\n" + POJASNILA_IT3 + "\n\n" + POJASNILA_IT3_A1 + "\n\n" + POJASNILA_IT3_A1_B, iteracija=3)
def mat_samo_skakaci_ne_oba_v1(q, c):
    """Ni res, da se obe študiji končata z matom samih skakačev (možnost a, »ne obe«; velja tudi, ko se
    ne konča nobena). Iteracija 3, korak A1, tretji razlog argumenta (možnost x)."""
    return not (mat_samo_skakaci(q["pgn"]) and mat_samo_skakaci(c["pgn"]))


KONCEPTI["mat_samo_skakaci_ne_oba"] = dict(KONCEPTI["mat_samo_skakaci_ne_oba_v1"])
mat_samo_skakaci_ne_oba = mat_samo_skakaci_ne_oba_v1


# ------------------------------------------------------------------ iteracija 4 · par No80_67377__No28_51096

# Kritična primera No108_57662__No108_54704 in No119_41981__No119_61286 sta preskočena (ekspertova besedila v
# out/abml/iter04_preskok.json). Prvotna razlaga para 67377–51096 je preklicana (iter04_razlage.json).

# Ekspertove besede dobesedno (popravljena razlaga kritičnega primera).
RAZLAGA_IT4 = """Why 67377 (Ilyin 1949) and 51096 (Gurgenidze1970) are different:

* 51096: it's about stopping the opponent's advanced pawns from promoting
* 67377: the opponent's king is stalemated (can't move), and there is only one piece that can move

So this is about different mechanisms of achieving a draw."""

# Ekspertove odločitve o možnostih (razlog »67377« (i), razlog »51096« (b), zapis Z), dobesedno.
POJASNILA_IT4 = """* Decision: reason “67377”: (i) recommended, or (ii).

I agree.

* Decision: reason “51096”: (a), (b) recommended, or (c).

I agree.

* Decision: encoding: X (closes at once, row 369 only), Y (broad, 23–24 inherited counter-examples), or Z (recommended, 3–5 counter-examples).

I agree."""


def zaprt_kralj(p: dict) -> bool:
    """Iteracija 4, razlog »67377«, možnost (i): v končnem položaju glavne linije je na potezi branilec, ni v
    šahu, njegov kralj nima legalne poteze, legalne poteze pa ima natanko ena branilčeva enota (figura ali kmet).
    Samo položaji glavne linije in legalne poteze v njih (dogovor iteracije 4: brez stranskih linij).
    POST HOC: med 167 remiji v Kuznetsovovih 450 velja natanko za skupino No80 (67377, 52789, 26370)."""
    b = _koncni(p)
    branilec = not _resevalec(p["result"])
    if b.turn != branilec or b.is_check():
        return False
    poteze = list(b.legal_moves)
    if not poteze:
        return False
    kralj = b.king(branilec)
    if any(m.from_square == kralj for m in poteze):
        return False
    return len({m.from_square for m in poteze}) == 1


def ustavljeni_kmetje(p: dict) -> bool:
    """Iteracija 4, razlog »51096«, možnost (b): branilec ima na začetku samo kralja in kmete (vsaj enega), na
    koncu glavne linije pa nima nobene figure (kmetje so ustavljeni ali je promovirana figura izgubljena).
    Šteje samo material na začetku in na koncu glavne linije. POST HOC."""
    b0, b1 = chess.Board(p["fen"]), _koncni(p)
    branilec = not _resevalec(p["result"])
    return (_figure(b0, branilec) == 0 and len(b0.pieces(chess.PAWN, branilec)) >= 1
            and _figure(b1, branilec) == 0)


def mehanizem_remija_v5(p: dict) -> str:
    """v5 (iteracija 4): kot v4, z dvema novima imenovanima mehanizmoma. Vrstni red: večni šah in napadi na
    figure (v3) imata prednost; nato zaprt kralj; nato ustavljeni kmetje; nato v4 (utrdba ali ostanek
    »remi brez ponavljanja« / »drugo ponavljanje«). Dobljene študije: »ni_remi«."""
    m3 = mehanizem_remija_v3(p)
    if m3 in ("ni_remi", "vecni_sah", "napadi_na_figure"):
        return m3
    if zaprt_kralj(p):
        return "zaprt_kralj"
    if ustavljeni_kmetje(p):
        return "ustavljeni_kmetje"
    return mehanizem_remija_v4(p)


MEHANIZMA_V5_NOVA = ("zaprt_kralj", "ustavljeni_kmetje")


@koncept("razlicen_mehanizem_remija_v5", razlaga=RAZLAGA_IT4 + "\n\n" + POJASNILA_IT4, iteracija=4)
def razlicen_mehanizem_remija_v5(q, c):
    """Zapis Z: obe študiji sta remi, mehanizma (v5) se razlikujeta in vsaj eden je NOV mehanizem iteracije 4
    (zaprt kralj ali ustavljeni kmetje). Stolpec razlicen_mehanizem_remija_it4 (F2: stolpca prejšnjih
    različic ostaneta). POST HOC."""
    mq, mc = mehanizem_remija_v5(q["pgn"]), mehanizem_remija_v5(c["pgn"])
    return ("ni_remi" not in (mq, mc)) and mq != mc and (mq in MEHANIZMA_V5_NOVA or mc in MEHANIZMA_V5_NOVA)


# Ekspertova razlaga protiprimera No5_90569__No5_33725 (korak A1), dobesedno.
POJASNILA_IT4_A1 = """Why 90569–33725 is similar (a Kuznetsov pair) - and what excludes them from my argument:

* 90569 - the solver's king gets stalemated
* 33725 - the solver's king gets stalemated"""

# Ekspertova odločitev v koraku A1 (možnost c), dobesedno.
POJASNILA_IT4_A1_B = """* Decision: A1 encoding: (a), (b) or (c) (recommended).

I confirm c - the recommended option."""


def pat_resevalca(p: dict) -> bool:
    """Iteracija 4, korak A1: glavna linija se konča s patom, na potezi je reševalec (»the solver's king gets
    stalemated«). Samo končni položaj glavne linije. POST HOC: nastalo ob protiprimeru No5_90569__No5_33725."""
    b = _koncni(p)
    return b.is_stalemate() and b.turn == _resevalec(p["result"])


def mehanizem_remija_v6(p: dict) -> str:
    """v6 (iteracija 4, korak A1, možnost c): kot v5, poleg tega je pat reševalca imenovan mehanizem. Vrstni red:
    večni šah in napadi na figure (v3); pat reševalca; zaprt kralj; ustavljeni kmetje; nato v4 (utrdba ali ostanek)."""
    m3 = mehanizem_remija_v3(p)
    if m3 in ("ni_remi", "vecni_sah", "napadi_na_figure"):
        return m3
    if pat_resevalca(p):
        return "pat_resevalca"
    if zaprt_kralj(p):
        return "zaprt_kralj"
    if ustavljeni_kmetje(p):
        return "ustavljeni_kmetje"
    return mehanizem_remija_v4(p)


@koncept("razlicen_mehanizem_remija_v6",
         razlaga=RAZLAGA_IT4 + "\n\n" + POJASNILA_IT4 + "\n\n" + POJASNILA_IT4_A1 + "\n\n" + POJASNILA_IT4_A1_B, iteracija=4)
def razlicen_mehanizem_remija_v6(q, c):
    """Zapis Z z mehanizmom v6: obe študiji sta remi, mehanizma (v6) se razlikujeta in vsaj eden je nov mehanizem iz
    razlage kritičnega primera (zaprt kralj ali ustavljeni kmetje); pat reševalca je imenovan, a ne šteje med nove
    (možnost c). Stolpec razlicen_mehanizem_remija_it4 (iteracija 4 je odprta). POST HOC."""
    mq, mc = mehanizem_remija_v6(q["pgn"]), mehanizem_remija_v6(c["pgn"])
    return ("ni_remi" not in (mq, mc)) and mq != mc and (mq in MEHANIZMA_V5_NOVA or mc in MEHANIZMA_V5_NOVA)


# Ekspertova razlaga protiprimera No43_80029__No43_38229 (korak A2), dobesedno. Njegova opomba o preverjanju linije
# <main> pri 80029 (knjiga sledi glavni liniji HHdb) je v iter04_razlage.json.
POJASNILA_IT4_A2 = """Why No43 main (80029) and No43 * (38229) are similar, and what excludes them from my argument:

* both sides have at least one passed pawn
* the solver only has a king and pawn(s)
* at some point (in these studies: after the first move), the white king stays behind: the opponent's pawn is at least two rows closer to promotion (compared to the white king)
* they both end in a draw, as white king reaches the opponent's pawn quadrant; 80029: 5.Kd4, 38229: 4.Kf4"""

# Ekspertove odločitve v koraku A2 (možnost c; definicije, kontekst na začetku), dobesedno.
POJASNILA_IT4_A2_B = """* Decision: A2 encoding: (c) (recommended) or (b).
I agree with c.

* Decision: confirm the definitions above, in particular that the context (king and pawns only; passed pawns on both sides) is read at the start.
I confirm."""


def _prosti_kmet(b: "chess.Board", polje: int, barva: bool) -> bool:
    """Prosti kmet (slovar): pred njim na isti ali sosednji liniji ni nasprotnikovega kmeta."""
    f, r = chess.square_file(polje), chess.square_rank(polje)
    vrste = range(r + 1, 8) if barva == chess.WHITE else range(0, r)
    nasprotni = chess.Piece(chess.PAWN, not barva)
    return not any(b.piece_at(chess.square(ff, rr)) == nasprotni
                   for ff in (f - 1, f, f + 1) if 0 <= ff <= 7 for rr in vrste)


def _vrst_do_promocije(polje: int, barva: bool) -> int:
    """Število vrst od polja do promocijske vrste kmetov barve `barva` (navadne vrste, brez dvojnega koraka)."""
    r = chess.square_rank(polje)
    return 7 - r if barva == chess.WHITE else r


def _v_kvadratu(kralj: int, polje: int, barva: bool) -> bool:
    """Pravilo kvadrata: kralj je v kvadratu kmeta na `polje`, ko je njegova razdalja (s poševnimi koraki) do
    promocijskega polja kvečjemu toliko, kolikor potez kmet še potrebuje (z dvojnim korakom z začetne vrste)."""
    cilj = chess.square(chess.square_file(polje), 7 if barva == chess.WHITE else 0)
    potez = _vrst_do_promocije(polje, barva) - (1 if chess.square_rank(polje) == (1 if barva == chess.WHITE else 6) else 0)
    return max(abs(chess.square_file(kralj) - chess.square_file(cilj)),
               abs(chess.square_rank(kralj) - chess.square_rank(cilj))) <= potez


def kralj_v_kvadratu(p: dict) -> bool:
    """Iteracija 4, korak A2 (možnost c): remi; na začetku ima reševalec samo kralja in vsaj enega kmeta, obe strani
    imata vsaj enega prostega kmeta; v nekem položaju glavne linije je branilčev prosti kmet vsaj 2 vrsti bližje svoji
    promocijski vrsti, kot je od nje oddaljen reševalčev kralj (»kralj zaostaja«); pozneje je reševalčev kralj takoj po
    svoji potezi v kvadratu tega kmeta (ista linija). Samo položaji glavne linije. POST HOC: nastalo ob protiprimeru
    No43_80029__No43_38229; med 167 remiji velja za 80029, 38229, 36200 (vsa No43) in 26289 (No145 glavna)."""
    if p["result"] != "1/2-1/2":
        return False
    b = chess.Board(p["fen"])
    res = _resevalec(p["result"])
    bran = not res
    if _figure(b, res) != 0 or not b.pieces(chess.PAWN, res):
        return False
    if not any(_prosti_kmet(b, s, res) for s in b.pieces(chess.PAWN, res)):
        return False
    if not any(_prosti_kmet(b, s, bran) for s in b.pieces(chess.PAWN, bran)):
        return False
    zaostaja = {}                                   # linija branilčevega prostega kmeta -> prva polpoteza zaostanka

    def _zaostanek(ply):
        k = b.king(res)
        for s in b.pieces(chess.PAWN, bran):
            if _prosti_kmet(b, s, bran) and _vrst_do_promocije(k, bran) - _vrst_do_promocije(s, bran) >= 2:
                zaostaja.setdefault(chess.square_file(s), ply)

    _zaostanek(0)
    for i, u in enumerate(p["uci"]):
        igralec = b.turn
        b.push(chess.Move.from_uci(u))
        if igralec == res:
            k = b.king(res)
            for s in b.pieces(chess.PAWN, bran):
                f = chess.square_file(s)
                if f in zaostaja and zaostaja[f] < i + 1 and _prosti_kmet(b, s, bran) and _v_kvadratu(k, s, bran):
                    return True
        _zaostanek(i + 1)
    return False


def mehanizem_remija_v7(p: dict) -> str:
    """v7 (iteracija 4, korak A2, možnost c): kot v6, poleg tega je »kralj v kvadratu« imenovan mehanizem. Vrstni red:
    večni šah in napadi na figure (v3); pat reševalca; kralj v kvadratu; zaprt kralj; ustavljeni kmetje; nato v4."""
    m3 = mehanizem_remija_v3(p)
    if m3 in ("ni_remi", "vecni_sah", "napadi_na_figure"):
        return m3
    if pat_resevalca(p):
        return "pat_resevalca"
    if kralj_v_kvadratu(p):
        return "kralj_v_kvadratu"
    if zaprt_kralj(p):
        return "zaprt_kralj"
    if ustavljeni_kmetje(p):
        return "ustavljeni_kmetje"
    return mehanizem_remija_v4(p)


@koncept("razlicen_mehanizem_remija_v7",
         razlaga=RAZLAGA_IT4 + "\n\n" + POJASNILA_IT4 + "\n\n" + POJASNILA_IT4_A1 + "\n\n" + POJASNILA_IT4_A1_B
         + "\n\n" + POJASNILA_IT4_A2 + "\n\n" + POJASNILA_IT4_A2_B, iteracija=4)
def razlicen_mehanizem_remija_v7(q, c):
    """Zapis Z z mehanizmom v7: obe študiji sta remi, mehanizma (v7) se razlikujeta in vsaj eden je nov mehanizem iz
    razlage kritičnega primera (zaprt kralj ali ustavljeni kmetje); pat reševalca in kralj v kvadratu sta imenovana, a
    ne štejeta med nove (možnost c v A1 in A2). Stolpec razlicen_mehanizem_remija_it4. POST HOC."""
    mq, mc = mehanizem_remija_v7(q["pgn"]), mehanizem_remija_v7(c["pgn"])
    return ("ni_remi" not in (mq, mc)) and mq != mc and (mq in MEHANIZMA_V5_NOVA or mc in MEHANIZMA_V5_NOVA)


# ------------------------------------------------------------------ iteracija 5 · par No32_82682__No51_56300

# Ekspertove besede dobesedno (razlaga kritičnega primera). Tretji razlog (»what is common to both studies: the solver has
# no pawns«) po odločitvi Q5 (i) ni pogoj argumenta; zapisan je le dobesedno.
RAZLAGA_IT5 = """Why are 82682 (Ratner 1925) and 56300 (Kuznetsov 1964) different:

* different goal: checkmate (82682) vs. trapped piece (56300)
* trapped piece: an undefended attacked piece that cannot move without being captured
* what is common to both studies: the solver has no pawns"""

# Ekspertove odločitve o možnostih (Q1 potrjeno, Q2 c, Q3 w1, Q4 X, Q5 i), dobesedno. Njegova opomba o glavni liniji No32 **
# (59798: lovec h8 je ujet v glavni liniji; stranske linije z oznako <main> ne gledamo) je v iter05_razlage.json.
POJASNILA_IT5 = """* Decisions: Q1 (confirm), Q2 (a/b/c), Q3 (w1/w2), Q4 (X/Y/W), Q5 (i/ii/iii).

I confirm all your recommended options.
Q1: confirm
Q2: c
Q3: w1
Q4: X
Q5: i"""

FIGURE_UJETE = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)     # Q1: figure, ne kmetje in ne kralj


def _polozaji(p: dict) -> list:
    """Vsi položaji glavne linije iz izvoza, od izhodišča do končnega."""
    b = chess.Board(p["fen"])
    out = [b.copy()]
    for u in p["uci"]:
        b.push(chess.Move.from_uci(u))
        out.append(b.copy())
    return out


def _napadeno_brez(b: "chess.Board", od: int, na: int, barva: bool) -> bool:
    """Ali `barva` napada polje `na`, če je polje `od` prazno (statična poizvedba po zasedenosti; nobena poteza se ne
    odigra). Na 450 študijah enako kot preverjanje položaja po potezi."""
    bb = b.copy(stack=False)
    bb.remove_piece_at(od)
    return bb.is_attacked_by(barva, na)


def _ujete_figure(b: "chess.Board", resevalec: bool) -> list:
    """Iteracija 5, Q1: polja branilčevih figur (D, T, L, S), ki so v položaju `b` UJETE — napada jih reševalec, branilec
    jih ne brani, vsaka njihova legalna poteza pa gre na polje, ki ga napada reševalec (ali legalne poteze nimajo).
    Samo položaji, v katerih je na potezi branilec in ni v šahu (sicer bi štele vilice s šahom)."""
    branilec = not resevalec
    if b.turn != branilec or b.is_check():
        return []
    out = []
    for t in FIGURE_UJETE:
        for sq in b.pieces(t, branilec):
            if not b.is_attacked_by(resevalec, sq) or b.is_attacked_by(branilec, sq):
                continue
            if all(_napadeno_brez(b, sq, m.to_square, resevalec) for m in b.legal_moves if m.from_square == sq):
                out.append(sq)
    return out


def ujeta_figura(p: dict) -> bool:
    """Iteracija 5, Q2 (c), Q3 (w1): reševalec zmaga in v nekem položaju glavne linije je branilčeva figura ujeta (Q1), nato
    jo reševalec v glavni liniji vzame (figura se sledi skozi branilčeve poteze) ali pa je v končnem položaju še ujeta.
    Samo položaji glavne linije in legalne poteze v njih. POST HOC: nastalo ob kritičnem primeru No32_82682__No51_56300
    (56300, No51 *: Bh7 ujet od 12.Kh6)."""
    if p["result"] == "1/2-1/2":
        return False
    res = _resevalec(p["result"])
    poz = _polozaji(p)
    if _ujete_figure(poz[-1], res):
        return True
    poteze = [chess.Move.from_uci(u) for u in p["uci"]]
    for i, b in enumerate(poz[:-1]):
        for s in _ujete_figure(b, res):
            for j in range(i, len(poteze)):
                m = poteze[j]
                if poz[j].turn != res and m.from_square == s:
                    s = m.to_square
                elif poz[j].turn == res and m.to_square == s:
                    return True
    return False


def cilj_v1(p: dict) -> str:
    """Iteracija 5, zapis X: »mat«, če se glavna linija konča z matom, ki ga da reševalec (mat ima prednost); sicer
    »ujeta_figura«, če velja ujeta_figura(p); sicer »drugo«."""
    b = _koncni(p)
    if b.is_checkmate() and b.turn != _resevalec(p["result"]):
        return "mat"
    return "ujeta_figura" if ujeta_figura(p) else "drugo"


@koncept("razlicen_cilj_v1", razlaga=RAZLAGA_IT5 + "\n\n" + POJASNILA_IT5, iteracija=5)
def razlicen_cilj_v1(q, c):
    """Zapis X (Q4): ena študija se konča z matom, druga je dobljena z ujeto figuro (cilj_v1). Stolpec razlicen_cilj.
    Tretji razlog ni pogoj (Q5 i). POST HOC."""
    return {cilj_v1(q["pgn"]), cilj_v1(c["pgn"])} == {"mat", "ujeta_figura"}


# Ekspertova razlaga protiprimera No32_82682__No32_68772 (korak A1) in njegova opomba o skupini No32, dobesedno. Drugi
# razlog (82682 po 4.Na5+) se opira na stranske linije in se ne kodira (Q9 i), prav tako ne prvi.
POJASNILA_IT5_A1 = """No32 ** (59798, Gorgiev 1959) and 68772 · M. Liburkin 1947 · No32 * are definitely similar - the bishop is trapped in both cases. So how are they similar to 82682 · E. Ratner 1925 · No32 main?

I can see why No32 ** (59798, Gorgiev 1959) is similar to No32 main (Ratner 1925): after 3... Bf8 in 59798, there is the same checkmate motif (see the screenshot).

So they may be on the same page since:

* No32 * and No32 ** are similar
* No32 ** (sideline) and No32 main are similar - but the main lines are far less similar


Why 82682 (Ratner 1925) and 68772 (Liburkin 1947) are similar and what excludes them from my argument:

* The black king is forced into the corner in both cases.
* Black has problems with the bishop. In 82682, this is obvious after 4.Na5+ and now every move except the king moving in the corner loses the bishop.
* The key difference between 56300 vs 82682  and 68772 vs 82682 is that where the the solver has a bishop, this bishop is of the opposite color bishop compared to the opponent's bishop."""

# Ekspertove odločitve v koraku A1 (Q6 β, Q7 začetek, Q8 s1 po »All recommended«, Q9 i), dobesedno.
POJASNILA_IT5_A1_B = """* Decisions: Q6 (β/α/γ), Q7 (start/end), Q8 (s1/s2), Q9 (i/ii).

All recommended:
(β) recommended: exactly one of the two studies has a solver bishop on the same colour as a defender bishop.
(start) recommended
(i) recommended: verbatim only"""


def _barvni_kompleks(sq: int) -> int:
    """0 = temno polje (kot a1), 1 = svetlo polje."""
    return (chess.square_file(sq) + chess.square_rank(sq)) % 2


def barva_lovcev(p: dict) -> str:
    """Iteracija 5, korak A1 (Q7 začetek, Q8 s1): razmerje barv lovcev v IZHODIŠČU glavne linije, kot značilka faze 1
    bishop_colour_complex (C9): »isto«, če je kateri reševalčev lovec na barvi katerega branilčevega lovca; »razlicno«, če
    imata obe strani lovce, a nobenega na skupni barvi; sicer »brez_lovca_resevalca« ali »brez_lovca_branilca«.
    POST HOC: nastalo ob protiprimeru No32_82682__No32_68772."""
    b = chess.Board(p["fen"])
    res = _resevalec(p["result"])
    lastni = {_barvni_kompleks(s) for s in b.pieces(chess.BISHOP, res)}
    tuji = {_barvni_kompleks(s) for s in b.pieces(chess.BISHOP, not res)}
    if not lastni:
        return "brez_lovca_resevalca"
    if not tuji:
        return "brez_lovca_branilca"
    return "isto" if lastni & tuji else "razlicno"


@koncept("istobarvna_lovca_samo_ena_v1",
         razlaga=RAZLAGA_IT5 + "\n\n" + POJASNILA_IT5 + "\n\n" + POJASNILA_IT5_A1 + "\n\n" + POJASNILA_IT5_A1_B, iteracija=5)
def istobarvna_lovca_samo_ena_v1(q, c):
    """Q6 (β): v natanko eni od obeh študij ima reševalec lovca na isti barvi kot branilčev lovec (barva_lovcev == »isto«,
    v izhodišču). Stolpec istobarvna_lovca_samo_ena; drugi razlog argumenta iteracije 5. POST HOC."""
    return (barva_lovcev(q["pgn"]) == "isto") != (barva_lovcev(c["pgn"]) == "isto")


# ------------------------------------------------------------------ iteracija 6 (kritični primer No41_81307__No41_74537)

# Ekspertova razlaga kritičnega primera (vrstica 66, No41 glavna – No41 *), dobesedno. Sporočilu je bil priložen posnetek
# zaslona s končnima položajema obeh glavnih linij.
RAZLAGA_IT6 = """Why 81307 (Kaminer 1927) and 74537 (Dolukhanov 1937) are similar:

* it's about the mating net in the final position: two knights next to the king can't prevent the decisive check, so they just block two squares to the defender's king - the knights are unable to jump between the attacking piece (in 81307: the bishop; in 74537: the rook) and the defender's king"""

# Ekspertova razlaga študije 48828 (No41 **) in odločitve Q1 (c), Q2 (ii) z dodatkom »nor capture the checker«, Q3 vsaj dve,
# Q4 obe, Q5 (n0), dobesedno. Sporočilu je bil priložen posnetek zapisa 48828 v HHdb (glavna linija in končni položaj).
POJASNILA_IT6 = """In order to answer the questions, I think it is useful to take a look at the other similar study first: 48828 (No41 **) - why is this study similar?

* again, we see two opponent's own pieces block the defender's king, while they can't prevent the check by the queen (a long-range piece)


* Q1 · Which units next to the mated king count (the defender’s own units on the king’s eight neighbouring squares)

(c) any defender units, pawns included, at least two: the general self-block. [(d) fails because 74537 actually has four blocking units, where pawns on d3 and f3 also count]

* Q2 · The check

(ii) a single check by a bishop, rook or queen with at least one empty square between it and the king, and none of the counted units can move to a square between (geometrically, ignoring pins). This is your “unable to jump between” [here I would add “nor capture the checker” to my explanation]


* Q3 · How many: at least two.

Yes, at least two.

* Q4 · Pair: both studies have the property (`…_oba`). The argument is for similar.

Yes.

* Q5 · “just block”

(n0) no further condition."""

DOLGOSEZNE = (chess.BISHOP, chess.ROOK, chess.QUEEN)     # Q2 (ii): lovec, trdnjava, dama


def _samoblokade(b: "chess.Board", branilec: bool) -> list:
    """Polja ob branilčevem kralju (osem sosednjih), na katerih stojijo branilčeve enote — figure ali kmetje (Q1 c)."""
    k = b.king(branilec)
    return [s for s in chess.SquareSet(chess.BB_KING_ATTACKS[k]) if b.color_at(s) == branilec]


def mat_s_samoblokado(p: dict) -> bool:
    """Iteracija 6 (Q1 c, Q2 ii z dodatkom »nor capture the checker«, Q3 vsaj dve, Q5 n0): glavna linija se konča z matom,
    ki ga da reševalec; na vsaj dveh poljih ob matiranem kralju stojijo branilčeve enote (figure ali kmetje); šah daje ena
    sama dolgosežna figura (lovec, trdnjava ali dama), med njo in kraljem je vsaj eno prazno polje, in nobena od teh enot
    nima psevdolegalne poteze (geometrično, vezave se ne upoštevajo) na polje med figuro in kraljem ali na polje figure, ki
    daje šah. Samo končni položaj glavne linije in poteze v njem. POST HOC: nastalo ob kritičnem primeru
    No41_81307__No41_74537 in ob 48828 (No41 **).
    """
    b = _koncni(p)
    branilec = not _resevalec(p["result"])
    if not b.is_checkmate() or b.turn != branilec:
        return False
    bloki = _samoblokade(b, branilec)
    if len(bloki) < 2:
        return False
    sahi = list(b.checkers())
    if len(sahi) != 1 or b.piece_type_at(sahi[0]) not in DOLGOSEZNE:
        return False
    med = chess.SquareSet(chess.between(sahi[0], b.king(branilec)))
    if not med:
        return False
    cilji = set(med) | {sahi[0]}
    return not any(m.from_square in bloki and m.to_square in cilji for m in b.pseudo_legal_moves)


@koncept("mat_s_samoblokado_oba_v1", razlaga=RAZLAGA_IT6 + "\n\n" + POJASNILA_IT6, iteracija=6)
def mat_s_samoblokado_oba_v1(q, c):
    """Q4: obe študiji se končata z matom s samoblokado (mat_s_samoblokado). Stolpec mat_s_samoblokado_oba; argument za
    razred »podobno«. POST HOC."""
    return mat_s_samoblokado(q["pgn"]) and mat_s_samoblokado(c["pgn"])


# ------------------------------------------------------------------ iteracija 7 (kritični primer No42_79993__No42_46822)

# Ekspertova razlaga kritičnega primera (vrstica 68, No42 glavna – No42 *), dobesedno.
RAZLAGA_IT7 = """Why 79993 (Ehrlich 1929) and 46822 (Gurgenidze 1975) are similar:

* the goal of both studies is to enable the promotion of the solver's advanced pawn
* both sides have only one piece
* the defender's piece is stronger than the solver's piece"""

# Ekspertove odločitve Q1 (b), Q2 (w1), Q3 (n), Q4 (a), Q5 (i), Q6 (trije stolpci _oba) po »All recommended«, dobesedno.
POJASNILA_IT7 = """* Decision: answer Q1–Q6 or “all recommended”

All recommended."""


def _promocija_resevalca(p: dict) -> bool:
    """Iteracija 7, Q1 (b): reševalec v glavni liniji promovira (v katero koli figuro) ali pa ima v končnem položaju glavne
    linije kmeta na svoji 7. vrsti. Samo položaji glavne linije; nobena poteza se ne odigra mimo nje."""
    res = _resevalec(p["result"])
    poz = _polozaji(p)
    for b, u in zip(poz[:-1], p["uci"]):
        if b.turn == res and chess.Move.from_uci(u).promotion:
            return True
    vrsta7 = 6 if res == chess.WHITE else 1
    return any(chess.square_rank(s) == vrsta7 for s in poz[-1].pieces(chess.PAWN, res))


def cilj_v2(p: dict) -> str:
    """Iteracija 7 (Q1 b, Q2 w1, Q3 n): kot cilj_v1, z novo vrednostjo »promocija«. Vrstni red: »mat« (glavna linija se konča
    z matom, ki ga da reševalec), »ujeta_figura« (ujeta_figura), »promocija« (reševalec zmaga in velja _promocija_resevalca),
    sicer »drugo«. Brez pogoja v izhodišču (Q3 n). POST HOC: nastalo ob kritičnem primeru No42_79993__No42_46822."""
    c = cilj_v1(p)
    if c != "drugo":
        return c
    return "promocija" if p["result"] != "1/2-1/2" and _promocija_resevalca(p) else "drugo"


def po_ena_figura(p: dict) -> bool:
    """Iteracija 7, Q4 (a): v izhodišču glavne linije ima vsaka stran natanko eno figuro (D, T, L, S); kralja in kmeti se ne
    štejejo, kmeti so lahko na obeh straneh. POST HOC."""
    b = chess.Board(p["fen"])
    return all(sum(len(b.pieces(t, stran)) for t in FIGURE_UJETE) == 1 for stran in (chess.WHITE, chess.BLACK))


def mocnejse_figure_branilca(p: dict) -> bool:
    """Iteracija 7, Q5 (i): v izhodišču glavne linije je vrednost branilčevih figur večja od vrednosti reševalčevih (S 3, L 3,
    T 5, D 9 po VREDNOST_FIGUR; kralja in kmeti se ne štejejo; lovec in skakač sta enako močna). Splošna oblika; skupaj s
    po_ena_figura da ekspertov razlog »the defender's piece is stronger than the solver's piece«. POST HOC."""
    b = chess.Board(p["fen"])
    res = _resevalec(p["result"])
    return _figure(b, not res) > _figure(b, res)


@koncept("cilj_promocija_oba_v1", razlaga=RAZLAGA_IT7 + "\n\n" + POJASNILA_IT7, iteracija=7)
def cilj_promocija_oba_v1(q, c):
    """Q6: cilj obeh študij je promocija (cilj_v2 == »promocija«). Stolpec cilj_promocija_oba; prvi razlog argumenta za
    razred »podobno«. POST HOC."""
    return cilj_v2(q["pgn"]) == "promocija" and cilj_v2(c["pgn"]) == "promocija"


@koncept("po_ena_figura_oba_v1", razlaga=RAZLAGA_IT7 + "\n\n" + POJASNILA_IT7, iteracija=7)
def po_ena_figura_oba_v1(q, c):
    """Q6: v obeh študijah ima v izhodišču vsaka stran natanko eno figuro (po_ena_figura). Stolpec po_ena_figura_oba; drugi
    razlog argumenta za razred »podobno«. POST HOC."""
    return po_ena_figura(q["pgn"]) and po_ena_figura(c["pgn"])


@koncept("mocnejse_figure_branilca_oba_v1", razlaga=RAZLAGA_IT7 + "\n\n" + POJASNILA_IT7, iteracija=7)
def mocnejse_figure_branilca_oba_v1(q, c):
    """Q6: v obeh študijah so v izhodišču branilčeve figure vrednejše od reševalčevih (mocnejse_figure_branilca). Stolpec
    mocnejse_figure_branilca_oba; tretji razlog argumenta za razred »podobno«. POST HOC."""
    return mocnejse_figure_branilca(q["pgn"]) and mocnejse_figure_branilca(c["pgn"])

# Ekspertova razlaga protiprimera No42_79993__No138_26717 (korak A1), dobesedno. Ekspert para ne vidi kot različnega (Q7 r:
# popravek oznake v »podobno«); nov koncept se ne kodira.
POJASNILA_IT7_A1 = """The pair is 79993 (No42 main, L. Ehrlich 1929) with 26717 (No138 **, F. Novitsky 1993). First of all, they look very similar - it's B+P vs. rook, and it's about promoting the advanced pawn. What makes 79993 and 26717 different:

* it's not about the number of solver’s pawns: after 4...Rxc8, it's only one advanced pawn
* it's not about promotion in the main line: in the final position, the pawn is still on a7
* it's not about rook checks either
* perhaps the solver’s check at the end of the main line - but that is not enough

I think we can claim that these two studies are similar. They also come from different Kuznetski's triples, so we can claim this."""

# Ekspertovi odločitvi Q7 (r, popravek oznake vrstice 309 v »podobno«) in Q8 (da: ocene modela za konstruirane negative se pred
# ekspertovo sodbo ne kažejo), dobesedno.
POJASNILA_IT7_A1_B = """* Q7: (r), (p) or (c).

I choose (r) recommended: correct the label-

* Q8 · Procedure (recommended: yes). From now on I will not show model scores for constructed negatives before you have judged them.

* Q8: yes or no.

I never look at your comments first - I always make a decision before looking at your reports, questions, etc. However, I do look at them later. It's important to document the procedure properly. In this sense, I think I'm ok with the recommended option (yes)."""


# ------------------------------------------------------------------ iteracija 8 (kritični primer No130_35905__No130_61291)

# Ekspertova razlaga kritičnega primera (vrstica 204, No130 glavna – No130 *), dobesedno. Možnost preskoka in vprašanje
# analitiku iz istega sporočila sta samo v iter08_razlage.json.
RAZLAGA_IT8 = """Why 35905 (Gurgenidze 1984, No130 main) and 61291 (Kuznetsov 1957, No130 *) are similar? It is really difficult to say. So I checked 29411 (Kralin 1990, No130 **): this study also ends in a stalemate, as No130 * does. So I would say:

* the common theme is stalemate
* however, in 35905, white avoids it with underpromotion to a bishop - and wins"""

# Ekspertove odločitve Q1 (p1), Q2 (a), Q3 (imena) po »All recommended«, dobesedno (med »(a), recommended« in »per study« je
# tabulator iz kopirane celice tabele). Pripomba o protiprimerih iz istega sporočila je samo v iter08_razlage.json.
POJASNILA_IT8 = """I agree with you. And one-ply check under certain condition should be feasible.

* Q1 · One-ply check. Until now no concept has played a move off the main line.

(p1), recommended: a concept may play one legal move in a main-line position and test whether the resulting position is stalemate, and nothing deeper.

* Q2 · What “the common theme is stalemate” means.

(a), recommended\tper study: the main line ends in stalemate, or the solver underpromotes on a move where the queen promotion would be stalemate

* Q3 · Names. For (a)–(c) I propose a per-study helper `patni_motiv` and a pair column `patni_motiv_oba` (concept `patni_motiv_oba_v1`).

Yes, patni_motiv etc. looks logical.

So all recommended."""


def _pat_po_potezi(b: "chess.Board", mv: "chess.Move") -> bool:
    """Iteracija 8, Q1 (p1): na kopiji položaja glavne linije odigra ENO legalno potezo in vrne, ali je nastali položaj pat.
    Nič globlje: brez nadaljnjih potez, brez iskanja, brez ocene. Nelegalna poteza vrne False."""
    if mv not in b.legal_moves:
        return False
    b2 = b.copy(stack=False)
    b2.push(mv)
    return b2.is_stalemate()


def _pat_izognjen_s_podpromocijo(p: dict) -> bool:
    """Iteracija 8, Q2 (a), drugi del: reševalec v glavni liniji podpromovira (v figuro, ki ni dama), promocija v damo z istega
    na isto polje pa bi bila pat (_pat_po_potezi). Samo položaji glavne linije in ena legalna poteza v njih. POST HOC."""
    res = _resevalec(p["result"])
    for b, u in zip(_polozaji(p)[:-1], p["uci"]):
        m = chess.Move.from_uci(u)
        if b.turn == res and m.promotion and m.promotion != chess.QUEEN:
            if _pat_po_potezi(b, chess.Move(m.from_square, m.to_square, promotion=chess.QUEEN)):
                return True
    return False


def patni_motiv(p: dict) -> bool:
    """Iteracija 8, Q2 (a): glavna linija se konča s patom (ne glede na to, katera stran je patirana) ali pa se reševalec patu
    izogne s podpromocijo (_pat_izognjen_s_podpromocijo). POST HOC: nastalo ob kritičnem primeru No130_35905__No130_61291."""
    return _polozaji(p)[-1].is_stalemate() or _pat_izognjen_s_podpromocijo(p)


@koncept("patni_motiv_oba_v1", razlaga=RAZLAGA_IT8 + "\n\n" + POJASNILA_IT8, iteracija=8)
def patni_motiv_oba_v1(q, c):
    """Q3: obe študiji imata patni motiv (patni_motiv). Stolpec patni_motiv_oba; argument za razred »podobno«. POST HOC."""
    return patni_motiv(q["pgn"]) and patni_motiv(c["pgn"])

# Ekspertova razlaga protiprimera No111_50471__No109_53719 (korak A1), dobesedno. Ekspert para vidi kot podobnega (Q4 r:
# popravek oznake v »podobno«); po Q5 (k0) se razlogi ne kodirajo.
POJASNILA_IT8_A1 = """Why are 50471 (Gurgenidze 1971, No111: main) and 53719 (Pogosyants 1967, No109: **) similar:

* the goal of the solver in both studies is stalemate: the solver is stalemated
* one of the sides sacrifices the queen which is not recaptured immediately:
   * in 50471: 3.Qf2+,  8.Qb4. 9.Qc3, 10. Qb4 (solver)
   * in 53719: 2...Qg4 (defender)"""

# Ekspertovi odločitvi Q4 (r: popravek oznake vrstice 416 v »podobno«) in Q5 (k0: razlogi se ne kodirajo) ter njegovo pojasnilo,
# kako je mislil drugi razlog (branje a), dobesedno.
POJASNILA_IT8_A1_B = """Q4 · How to resolve counter-example 416

* (r), recommended: correct the label of row 416 to similar in step A1, keeping the same argument. Preview: m-score 0.6669, 12 counter-examples. The next one is row 317 (78780, No47 main, H. Gininger 1930 – 44345, No123 *, J. Rusinek 1977), which I will present after A1 runs.

I accept this.

Q5 · Should your reasons be coded?

* (k0), recommended: record your text verbatim and code nothing, as with the correction in iteration 7.

OK, I agree.

This is what I meant:
(a) A side moves its queen to a square where the opponent can legally take it and no own unit defends it, and the next main-line move does not take it
Both studies in the counterexample had at least one such move."""


# ------------------------------------------------------------------ iteracija 8, korak A2 (protiprimer No47_78780__No123_44345)

# Ekspertova sodba protiprimera No47_78780__No123_44345 (vrstica 317), dobesedno: para vidi kot podobnega (Q6 r: popravek oznake
# v »podobno«).
POJASNILA_IT8_A2 = """Similar: it's stalemate and several pieces without pawns participate in the final position"""

# Ekspertovi odločitvi Q6 (r) in Q7 (k1: razlog se kodira kot ločen stolpec zunaj argumenta, z ekspertovim branjem »vsaj štiri
# figure (K, D, T, L, S) in noben kmet«), dobesedno.
POJASNILA_IT8_A2_B = """Q6 · How to resolve counter-example 317

* (r), recommended: correct the label of row 317 to similar in step A2, keeping the same argument. Your verdict “Similar” is unqualified. Preview: m-score 0.6926, 11 counter-examples. The next one is row 266 (87963, No16 main, F. Lazard 1909 – 67040, No9 *, V. Yakhontov 1950).


Q7 · Should your reason be coded?
(k1): code it as a separate column outside the argument, with one of these readings:
The stalemate net is made by at least four pieces (K, Q, R, B or N) and no pawn

I think this is what makes this pair similar - several pieces participate in the stalemate - in both cases 4 pieces, and I included the king."""


def _patna_kletka(p: dict):
    """Iteracija 8, korak A2: patna kletka (glosar) končnega položaja glavne linije. Če je končni položaj pat, vrne množico polj
    enot strani, ki ni patirana, ki napadajo vsaj eno polje ob patiranem kralju (prazno ali zasedeno; kot `stalemate_cage_pieces`
    iz 1. faze, a šteje enote, ne vrst). Sicer None. Samo končni položaj glavne linije; nobena poteza se ne odigra."""
    b = _koncni(p)
    if not b.is_stalemate():
        return None
    kralj = b.king(b.turn)
    enote = set()
    for sq in chess.SquareSet(chess.BB_KING_ATTACKS[kralj]):
        enote |= set(b.attackers(not b.turn, sq))
    return enote


def patna_kletka_stiri_figure(p: dict) -> bool:
    """Iteracija 8, korak A2 (Q7 k1): glavna linija se konča s patom, patno kletko (_patna_kletka) sestavljajo vsaj štiri figure
    (kralj, dama, trdnjava, lovec ali skakač) in v njej ni kmeta. POST HOC: nastalo ob protiprimeru No47_78780__No123_44345;
    meja štirih figur je ekspertova (»in both cases 4 pieces«)."""
    enote = _patna_kletka(p)
    if enote is None:
        return False
    b = _koncni(p)
    if any(b.piece_type_at(sq) == chess.PAWN for sq in enote):
        return False
    return len(enote) >= 4


@koncept("patna_kletka_stiri_figure_oba_v1", razlaga=POJASNILA_IT8_A2 + "\n\n" + POJASNILA_IT8_A2_B, iteracija=8)
def patna_kletka_stiri_figure_oba_v1(q, c):
    """Q7 (k1): obe študiji imata patno kletko iz vsaj štirih figur brez kmeta (patna_kletka_stiri_figure). Stolpec
    patna_kletka_stiri_figure_oba; ni v argumentu. POST HOC."""
    return patna_kletka_stiri_figure(q["pgn"]) and patna_kletka_stiri_figure(c["pgn"])


# ------------------------------------------------------------------ iteracija 8, korak A3 (protiprimer No16_87963__No9_67040)

# Ekspertova razlaga protiprimera No16_87963__No9_67040 (vrstica 266), dobesedno: para vidi kot različnega; razlog postane drugi
# razlog argumenta.
POJASNILA_IT8_A3 = """Why are 87963 · F. Lazard 1909 · No16 main and 67040 · V. Yakhontov 1950 · No9 * different:

* stalemate with pawns (87963) vs. stalemate with pieces (67040)"""

# Ekspertovi odločitvi Q9 (a: vrsta pata po gradivu strani, ki patira) in Q10 (imena), dobesedno (med »(a), recommended« in
# »Pawns« je tabulator iz kopirane celice tabele).
POJASNILA_IT8_A3_B = """* Q9 · What “stalemate with pawns” means

(a), recommended\tPawns if the stalemating side has no piece (Q, R, B, N) on the board in the stalemate position, otherwise pieces. A stalemate avoided by underpromotion counts as pieces, because the queen promotion would give the solver a queen

* Q10 · Names

I agree with recommended names."""


def vrsta_pata(p: dict):
    """Iteracija 8, korak A3 (Q9 a): vrsta pata v patnem motivu (patni_motiv). Če se glavna linija konča s patom: »kmeti«, če
    stran, ki patira (ni na potezi), v končnem položaju nima nobene figure (dama, trdnjava, lovec, skakač), sicer »figure«. Če se
    reševalec patu izogne s podpromocijo (_pat_izognjen_s_podpromocijo): »figure«, ker bi mu promocija v damo dala damo. Sicer
    None. Samo položaji glavne linije; za izogib velja Q1 (p1). POST HOC: nastalo ob protiprimeru No16_87963__No9_67040."""
    b = _koncni(p)
    if b.is_stalemate():
        stran = not b.turn
        ima_figuro = any(b.pieces(t, stran) for t in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT))
        return "figure" if ima_figuro else "kmeti"
    if _pat_izognjen_s_podpromocijo(p):
        return "figure"
    return None


@koncept("enaka_vrsta_pata_v1", razlaga=POJASNILA_IT8_A3 + "\n\n" + POJASNILA_IT8_A3_B, iteracija=8)
def enaka_vrsta_pata_v1(q, c):
    """Q9 (a), Q10: obe študiji imata vrsto pata (vrsta_pata) in ta je enaka. Stolpec enaka_vrsta_pata; drugi razlog argumenta
    {patni_motiv_oba, enaka_vrsta_pata}. POST HOC."""
    a, b = vrsta_pata(q["pgn"]), vrsta_pata(c["pgn"])
    return a is not None and a == b


# ------------------------------------------------------------------ iteracija 8, korak A4 (protiprimer No20_86516__No22_45429)

# Ekspertova razlaga protiprimera No20_86516__No22_45429 (vrstica 272), dobesedno: para vidi kot različnega.
POJASNILA_IT8_A4 = """They are different.
86516 (Mattison 1914): stalemate with a pin - white bishop is pinned
45429 (Rusinek 1976): stalemate with four pieces"""

# Ekspertova dopolnitev iste razlage (rob deske), dobesedno.
POJASNILA_IT8_A4_B = """Let's see if it helps to refine the argument:

86516 (Mattison 1914): stalemate on the edge of the board
45429 (Rusinek 1976): stalemate with four pieces, NOT stalemate on the edge of the board"""

# Ekspertove odločitve (rob vključuje kote; Q11 g; Q12 imena), dobesedno (za »(g), recommended« je tabulator iz kopirane celice).
# Stolpec, ki ga besedilo imenuje »enak_rob_pata«, se po ekspertovi pripombi imenuje pat_na_robu_enako (kot stolpci *_enako).
POJASNILA_IT8_A4_C = """* The edge must include the corners.

I agree. In 86516, the king is in the corner.

* Q11 (revised) · How to use the edge reason

(g), recommended\t{patni_motiv_oba, enaka_vrsta_pata_a4 (pawns / four-piece / other pieces, as in d), enak_rob_pata}

* Q12 · Names (for g)

The names are not so important, because we plan to rename them to English names at the end. However, "enak_rob_pata" seems less understandable. Why "enak" (the same, equal)? "pat_na_robu" is understandable."""


def vrsta_pata_v2(p: dict):
    """Iteracija 8, korak A4 (Q11 g, vrednosti kot v možnosti d): vrsta pata v treh vrednostih. »kmeti« (kot vrsta_pata),
    »stiri_figure« (vrsta_pata je »figure« in patna_kletka_stiri_figure), »druge_figure« (ostali pati s figurami), sicer None.
    Pat, ki se mu reševalec izogne s podpromocijo, je »druge_figure« (ni končnega pata, torej ni patne kletke štirih figur).
    POST HOC: nastalo ob protiprimeru No20_86516__No22_45429."""
    t = vrsta_pata(p)
    if t is None or t == "kmeti":
        return t
    return "stiri_figure" if patna_kletka_stiri_figure(p) else "druge_figure"


@koncept("enaka_vrsta_pata_v2", razlaga=POJASNILA_IT8_A4 + "\n\n" + POJASNILA_IT8_A4_B + "\n\n" + POJASNILA_IT8_A4_C, iteracija=8)
def enaka_vrsta_pata_v2(q, c):
    """Q11 (g): obe študiji imata vrsto pata (vrsta_pata_v2) in ta je enaka. Stolpec enaka_vrsta_pata_a4 (nov stolpec; stolpec
    enaka_vrsta_pata iz A3 ostane nespremenjen); drugi razlog argumenta. POST HOC."""
    a, b = vrsta_pata_v2(q["pgn"]), vrsta_pata_v2(c["pgn"])
    return a is not None and a == b


def _na_robu(sq: int) -> bool:
    """Polje na robu deske (linija a ali h ali vrsta 1 ali 8); koti so vključeni."""
    return chess.square_file(sq) in (0, 7) or chess.square_rank(sq) in (0, 7)


def pat_na_robu(p: dict):
    """Iteracija 8, korak A4 (Q11 g): kralj, ki je ali bi bil patiran, stoji na robu deske (koti vključeni). Končni pat: kralj
    strani na potezi v končnem položaju glavne linije. Pat, ki se mu reševalec izogne s podpromocijo: branilčev kralj v položaju
    glavne linije, v katerem reševalec podpromovira (promocija v damo kralja ne premakne; položaja po njej se ne bere). Sicer
    None. POST HOC: nastalo ob protiprimeru No20_86516__No22_45429."""
    b = _koncni(p)
    if b.is_stalemate():
        return _na_robu(b.king(b.turn))
    res = _resevalec(p["result"])
    for b, u in zip(_polozaji(p)[:-1], p["uci"]):
        m = chess.Move.from_uci(u)
        if b.turn == res and m.promotion and m.promotion != chess.QUEEN:
            if _pat_po_potezi(b, chess.Move(m.from_square, m.to_square, promotion=chess.QUEEN)):
                return _na_robu(b.king(not res))
    return None


@koncept("pat_na_robu_enako_v1", razlaga=POJASNILA_IT8_A4 + "\n\n" + POJASNILA_IT8_A4_B + "\n\n" + POJASNILA_IT8_A4_C, iteracija=8)
def pat_na_robu_enako_v1(q, c):
    """Q11 (g): obe študiji imata pat ali pat, ki se mu reševalec izogne (pat_na_robu ni None), in kralj je v obeh na robu ali v
    obeh ne. Stolpec pat_na_robu_enako; tretji razlog argumenta. POST HOC."""
    a, b = pat_na_robu(q["pgn"]), pat_na_robu(c["pgn"])
    return a is not None and a == b


# ------------------------------------------------------------------ iteracija 8, korak A5 (protiprimer No140_30522__No33_44475)

# Ekspertova razlaga protiprimera No140_30522__No33_44475 (vrstica 462), dobesedno (presledek na koncu prve vrstice je ekspertov).
POJASNILA_IT8_A5 = """44475 (Gurgenidze 1977): stalemate with a desperado rook 
White king is stalemated so the rook cannot be taken... eventually it is taken and so it ends in a draw."""

# Ekspertove odločitve Q13 (različno), Q14 (v: nova različica drugega razloga z vrednostjo »desperado«) in Q15 (imena), dobesedno.
POJASNILA_IT8_A5_B = """* Q13 · Your verdict. Your note gives no explicit verdict. I read it as different: 44475 reaches its stalemate through a desperado rook, while 30522 reaches it through a quiet king move (12…Ke7). Please confirm.

Yes, I meant different.

* Q14 · How to resolve row 462 (the argument already has three reasons)

(v), recommended: make a new version of the second reason. The stalemate type gets a fourth value, desperado: a stalemate reached with a desperado rook, which takes precedence over the other values.

* Q15 · Names (for v)

The helper would be `vrsta_pata_v3`, with values kmeti / stiri_figure / desperado / druge_figure. The concept would be `enaka_vrsta_pata_v3`, in the column `enaka_vrsta_pata_a5`
I agree.

So all recommended."""


def vrsta_pata_v3(p: dict):
    """Iteracija 8, korak A5 (Q14 v): vrsta pata v štirih vrednostih. »desperado«, če ima študija s patnim motivom desperado
    trdnjavo (desperado_trdnjava iz 2. iteracije, nespremenjena; ima prednost pred ostalimi vrednostmi), sicer vrsta_pata_v2
    (»kmeti«, »stiri_figure«, »druge_figure«), brez patnega motiva None. POST HOC: nastalo ob protiprimeru
    No140_30522__No33_44475; med 67 študijami s patnim motivom ima desperado trdnjavo le 44475."""
    t = vrsta_pata_v2(p)
    if t is None:
        return None
    return "desperado" if desperado_trdnjava(p) else t


@koncept("enaka_vrsta_pata_v3", razlaga=POJASNILA_IT8_A5 + "\n\n" + POJASNILA_IT8_A5_B, iteracija=8)
def enaka_vrsta_pata_v3(q, c):
    """Q14 (v), Q15: obe študiji imata vrsto pata (vrsta_pata_v3) in ta je enaka. Stolpec enaka_vrsta_pata_a5 (nov; stolpca
    enaka_vrsta_pata in enaka_vrsta_pata_a4 ostaneta nespremenjena); drugi razlog argumenta. POST HOC."""
    a, b = vrsta_pata_v3(q["pgn"]), vrsta_pata_v3(c["pgn"])
    return a is not None and a == b


# ------------------------------------------------------------------ iteracija 8, korak A6 (protiprimer No46_80417__No111_47655)

# Ekspertova razlaga protiprimera No46_80417__No111_47655 (vrstica 315), dobesedno: para vidi kot različnega.
POJASNILA_IT8_A6 = """I agree they are different.

80417 (Gurvich 1928)
47655 (Kralin 1974): stalemate with a pinned piece, several pawns on board (they can't move)"""

# Ekspertova izpopolnjena razlaga (brez vezave; kodira se samo ta), dobesedno.
POJASNILA_IT8_A6_B = """I can refine my argument:

different
80417 (Gurvich 1928)
47655 (Kralin 1974): stalemated side has several pawns on board"""

# Ekspertovi odločitvi Q18 (s3: vsaj trije kmetje) in Q19 (imena), dobesedno.
POJASNILA_IT8_A6_C = """* Q18 · What “several pawns” means
* The new value kmeti_patirane_strani (pawns of the stalemated side) goes into the stalemate type. It applies only to stalemates that would otherwise be druge_figure, so desperado, kmeti and stiri_figure keep precedence.

(s3), recommended

* Q19 · Names
* I propose a helper `vrsta_pata_v4` with the value kmeti_patirane_strani, the concept `enaka_vrsta_pata_v4`, and a new column `enaka_vrsta_pata_a6`. The `a5` column would stay unchanged in the table.

I agree."""


def vrsta_pata_v4(p: dict):
    """Iteracija 8, korak A6 (Q18 s3): vrsta pata v petih vrednostih. Kot vrsta_pata_v3; pat, ki bi bil sicer »druge_figure«, je
    »kmeti_patirane_strani«, če ima patirana stran (na potezi v končnem položaju glavne linije) vsaj tri kmete. Pat, ki se mu
    reševalec izogne s podpromocijo, ostane »druge_figure« (ni končnega pata). Samo končni položaj glavne linije.
    POST HOC: nastalo ob protiprimeru No46_80417__No111_47655."""
    t = vrsta_pata_v3(p)
    if t != "druge_figure":
        return t
    b = _koncni(p)
    if b.is_stalemate() and len(b.pieces(chess.PAWN, b.turn)) >= 3:
        return "kmeti_patirane_strani"
    return t


@koncept("enaka_vrsta_pata_v4", razlaga=POJASNILA_IT8_A6 + "\n\n" + POJASNILA_IT8_A6_B + "\n\n" + POJASNILA_IT8_A6_C, iteracija=8)
def enaka_vrsta_pata_v4(q, c):
    """Q18 (s3), Q19: obe študiji imata vrsto pata (vrsta_pata_v4) in ta je enaka. Stolpec enaka_vrsta_pata_a6 (nov; stolpci
    enaka_vrsta_pata, _a4 in _a5 ostanejo nespremenjeni); drugi razlog argumenta. POST HOC."""
    a, b = vrsta_pata_v4(q["pgn"]), vrsta_pata_v4(c["pgn"])
    return a is not None and a == b


# ------------------------------------------------------------------ iteracija 8, korak A7 (protiprimer No46_80417__No29_36998)

# Ekspertova odločitev o politiki protiprimerov (Q20 q1) pred sodbo vrstice 314, dobesedno.
POJASNILA_IT8_A7_POLITIKA = """*  Q20 · Policy (my recommendation first)

* (q1), recommended:
   1. Every counter-example gets a one-line verdict, which is cheap and uncontaminated.
   2. If your verdict is similar, the label is corrected.
   3. If it is different, the argument is refined only if the reason fits as a new version of one of the three reasons and keeps all your earlier verdicts.
   4. Otherwise the pair is accepted as an exception, logged in your words, and the iteration closes with `ne_vem`.


I agree. It's not too difficult to get a one-line verdict. And sometimes useful new features may emerge. I'll continue with all three."""

# Ekspertova sodba protiprimera No46_80417__No29_36998 (vrstica 314), dobesedno: para vidi kot različnega.
POJASNILA_IT8_A7 = """different
80417: underpromotion to achieve stalemate
36998: promotion to a queen to achieve stalemate (the queen is captured, resulting in a stalemate)"""

# Ekspertovi odločitvi Q21 (t: vlogi promocije se primerjata le, kadar ju imata obe študiji) in Q22 (imena), dobesedno.
POJASNILA_IT8_A7_B = """* Q21 · How to resolve row 314

(t), recommended: a new version of the second reason. The column `enaka_vrsta_pata_a7` is yes when the stalemate type (as in `a6`) is the same and the promotion roles do not conflict.

* Preview: m-score 0.8896, with row 444 as the only counter-example left.
* No similar pair is lost compared with A6, and all your earlier verdicts are kept.
* It is post hoc, defined from row 314.


* Q22 · Names (for t)
* I propose a helper `vloga_promocije` (values podpromocija / dama_zrtev), the concept `enaka_vrsta_pata_v5`, and a new column `enaka_vrsta_pata_a7`.

I agree."""


def vloga_promocije(p: dict):
    """Iteracija 8, korak A7 (Q21 t): vloga reševalčeve promocije pri patu. Če se glavna linija ne konča s patom reševalca
    (pat_resevalca), vrne None; sicer množico (frozenset) vlog: »podpromocija«, če reševalec v glavni liniji vsaj enkrat
    podpromovira (T, L ali S); »dama_zrtev«, če reševalec promovira v damo in branilec prav to damo (sledena skozi njene
    poteze) vzame z zadnjo potezo glavne linije, ki da pat. Samo položaji in poteze glavne linije.
    POST HOC: nastalo ob protiprimeru No46_80417__No29_36998."""
    if not pat_resevalca(p):
        return None
    res = _resevalec(p["result"])
    vloge, dame = set(), []
    zadnja = len(p["uci"]) - 1
    for i, (b, u) in enumerate(zip(_polozaji(p)[:-1], p["uci"])):
        m = chess.Move.from_uci(u)
        if b.turn == res:
            if m.promotion:
                if m.promotion == chess.QUEEN:
                    dame.append(m.to_square)
                else:
                    vloge.add("podpromocija")
            elif m.from_square in dame:
                dame[dame.index(m.from_square)] = m.to_square
        elif m.to_square in dame:
            if i == zadnja:
                vloge.add("dama_zrtev")
            dame.remove(m.to_square)
    return frozenset(vloge)


@koncept("enaka_vrsta_pata_v5", razlaga=POJASNILA_IT8_A7 + "\n\n" + POJASNILA_IT8_A7_B, iteracija=8)
def enaka_vrsta_pata_v5(q, c):
    """Q21 (t), Q22: vrsta pata je enaka (enaka_vrsta_pata_v4) in vlogi promocije (vloga_promocije) si ne nasprotujeta: par ne
    ustreza le, če imata obe študiji neprazno vlogo in sta vlogi različni. Stolpec enaka_vrsta_pata_a7 (nov; prejšnji stolpci
    vrste pata ostanejo nespremenjeni); drugi razlog argumenta. POST HOC."""
    if not enaka_vrsta_pata_v4(q, c):
        return False
    a, b = vloga_promocije(q["pgn"]), vloga_promocije(c["pgn"])
    return not (a and b and a != b)


# ------------------------------------------------------------------ iteracija 8, korak A8 (protiprimer No130_35905__No146_44284)

# Ekspertova sodba protiprimera No130_35905__No146_44284 (vrstica 444, dvojček kritičnega para), dobesedno.
POJASNILA_IT8_A8 = """different
35905: 
44284: several pawns promoted to queen(s), the queen is offered several times"""

# Ekspertova poenostavljena razlaga istega para, dobesedno. Kodira se samo »several pawns promoted to queens«; drugačen končni
# izid se ne kodira, ker je tudi kritični par (35905 zmaga, 61291 remi) z različnima izidoma.
POJASNILA_IT8_A8_B = """* The cost: the value singles out 44284 alone among the 450 studies. It is post hoc, defined from row 444. With “at least two” instead of three, (x1) would also drop Kuznetsov pair 14 (No9 main – No9 *).

We really don't need to take my entire argument into account. It's too specific.

I would argue they are different based on this already:
35905: underpromotion
44284: several pawns promoted to queens
Besides, the studies have different final result."""

# Ekspertovi odločitvi Q25 (y3: vsaj tri promocije v damo) in Q26 (imena), dobesedno.
POJASNILA_IT8_A8_C = """* Q25 · How to code “several pawns promoted to queens”

(y3), recommended

* Q26 · Names
* I propose a helper `vrsta_pata_v5` with the value vec_promocij_v_damo, the concept `enaka_vrsta_pata_v6`, and a new column `enaka_vrsta_pata_a8`. The `a7` column would stay unchanged.

I agree."""


def _st_promocij_v_damo(p: dict) -> int:
    """Število reševalčevih promocij v damo v glavni liniji."""
    res = _resevalec(p["result"])
    return sum(1 for b, u in zip(_polozaji(p)[:-1], p["uci"])
               if b.turn == res and chess.Move.from_uci(u).promotion == chess.QUEEN)


def vrsta_pata_v5(p: dict):
    """Iteracija 8, korak A8 (Q25 y3): vrsta pata v šestih vrednostih. Kot vrsta_pata_v4; pat, ki bi bil sicer »druge_figure«, je
    »vec_promocij_v_damo«, če reševalec v glavni liniji vsaj trikrat promovira v damo (»several« kot pri Q18). Pat, ki se mu
    reševalec izogne s podpromocijo, ostane »druge_figure«, razen če bi imel tri promocije v damo. Samo poteze glavne linije.
    POST HOC: nastalo ob protiprimeru No130_35905__No146_44284."""
    t = vrsta_pata_v4(p)
    if t != "druge_figure":
        return t
    return "vec_promocij_v_damo" if _st_promocij_v_damo(p) >= 3 else t


@koncept("enaka_vrsta_pata_v6", razlaga=POJASNILA_IT8_A8 + "\n\n" + POJASNILA_IT8_A8_B + "\n\n" + POJASNILA_IT8_A8_C, iteracija=8)
def enaka_vrsta_pata_v6(q, c):
    """Q25 (y3), Q26: vrsta pata (vrsta_pata_v5) je enaka in vlogi promocije (vloga_promocije) si ne nasprotujeta, kot pri
    enaka_vrsta_pata_v5. Stolpec enaka_vrsta_pata_a8 (nov; prejšnji stolpci vrste pata ostanejo nespremenjeni); drugi razlog
    argumenta. POST HOC."""
    a, b = vrsta_pata_v5(q["pgn"]), vrsta_pata_v5(c["pgn"])
    if a is None or a != b:
        return False
    ra, rb = vloga_promocije(q["pgn"]), vloga_promocije(c["pgn"])
    return not (ra and rb and ra != rb)


# ------------------------------------------------------------------ iteracija 9 (kritični primer No8_90218__No15_84475)

# Ekspertova razlaga kritičnega primera (vrstica 252, No8 glavna – No15 *; konstruiran negativ z oznako »različno«),
# dobesedno. Skupni element (mat da lovec, edina reševalčeva figura brez kmetov) je po Q6 (i) samo zapisan, ni pogoj.
# Obvestilo o dnevniku iteracije 8 iz istega sporočila je samo v iter09_razlage.json.
RAZLAGA_IT9 = """Why 90218 (No8 main, A. Troitzky 1895, 1-0) and 84475 (No15 *, L. Kubbel 1922, 1-0) are different:

* 90218: checkmate in the corner
* 84475: checkmate is in the middle of the board (that is: not on the edge and not in the corner)
In both studies, the checkmate is delivered by the bishop - the only solver's piece (not counting pawns)."""

# Ekspertove odločitve Q4 (b), Q5 (k1), Q6 (i), Q7 (imena) in Q2 (b: prikaz protiprimerov po številki vrstice), dobesedno.
POJASNILA_IT9 = """* Q4 · Which pairs count as “different place of the mate” (both lines must end in the solver’s mate):

(b) zones differ (corner / edge / middle), recommended (start broad)

* Q5 · Corner.

(k1) The four corner squares, as phase-1 `in_corner`. Recommended.

* Q6 · Your common element (“delivered by the bishop – the only solver’s piece”).

(i) Recorded verbatim, not a condition, as iteration 5 Q5 (i) did with “the solver has no pawns”. Recommended.

* Q7 · Names. Helper `kraj_mata` (kot / rob / sredina), concept `razlicen_kraj_mata_v1`, column `razlicen_kraj_mata`. The prefix `razlicen_` follows `razlicen_cilj`, because the column is true when the two differ.

I agree.

* Q2 (still open) · Display order of counter-examples. It matters here. Under (b), the first counter-example by row number is row 11, while the tool’s order (by model error) puts a different row first; the same holds under (c). Recommended: (b), sorting only in the step cell’s print and display lines.

OK, I agree."""


def _v_kotu(sq: int) -> bool:
    """Iteracija 9, Q5 (k1): eno od štirih kotnih polj (a1, a8, h1, h8), enako kot in_corner v studies_features.py."""
    return chess.square_file(sq) in (0, 7) and chess.square_rank(sq) in (0, 7)


def kraj_mata(p: dict):
    """Iteracija 9, Q4 (b), Q5 (k1): če se glavna linija konča z matom, ki ga da reševalec, območje polja matiranega kralja v
    končnem položaju: »kot« (a1, a8, h1, h8), »rob« (drugo polje linije a ali h ali vrste 1 ali 8) ali »sredina« (b2–g7);
    sicer None. Samo končni položaj glavne linije. POST HOC: nastalo ob kritičnem primeru No8_90218__No15_84475."""
    b = _koncni(p)
    if not b.is_checkmate() or b.turn == _resevalec(p["result"]):
        return None
    k = b.king(b.turn)
    if _v_kotu(k):
        return "kot"
    return "rob" if _na_robu(k) else "sredina"


@koncept("razlicen_kraj_mata_v1", razlaga=RAZLAGA_IT9 + "\n\n" + POJASNILA_IT9, iteracija=9)
def razlicen_kraj_mata_v1(q, c):
    """Q4 (b), Q7: obe glavni liniji se končata z matom, ki ga da reševalec (kraj_mata ni None), matirana kralja pa stojita v
    različnih območjih (kot / rob / sredina). Stolpec razlicen_kraj_mata; argument za razred »različno«. Skupni element iz
    razlage (mat da lovec, edina reševalčeva figura) ni pogoj (Q6 i). POST HOC."""
    a, b = kraj_mata(q["pgn"]), kraj_mata(c["pgn"])
    return a is not None and b is not None and a != b

# Ekspertova razlaga protiprimera No7_90159__No7_83342 (korak A1; Kuznetsovov par, No7 glavna – No7 **), dobesedno. Sporočilu je
# bil priložen posnetek zaslona obeh študij v HHdb po podpromociji (6.c8=R, 6.h8=R); izpis celice A0 iz istega sporočila je samo
# v iter09_razlage.json. Prvi razlog (podpromocija je potrebna zaradi pata) se opira na stranski liniji (6.c8=Q? Rc4+ 7.Qxc4,
# 6.h8=Q? Rd8+ 7.Qxd8; pat tri polpoteze pozneje) in se ne kodira; drugi razlog da novo različico razloga (Q8 v).
POJASNILA_IT9_A1 = """Why are 90159 (F. Saavedra & G. Barbier 1895, No7 main) and 83342 (A. Troitzky 1924, No7 **) similar:

* underpromotion to rook (it is necessary to avoid stalemate, but that is not visible with a single-ply seach)
* checkmate with the rook in the edge of the board: and I count corner as the edge of the board, too"""

# Ekspertovi odločitvi Q8 (v) in Q9 (imena), dobesedno.
POJASNILA_IT9_A1_B = """* Q8 · How to resolve row 11 (a Kuznetsov pair, so ground truth similar):

(v) A new version of reason 1, recommended. It uses two zones: edge (corners included) versus middle. This is your sentence “I count corner as the edge of the board, too”, and the same convention as iteration 8’s `pat_na_robu`.

* Row 252 stays covered (corner counts as edge, against middle), so your earlier verdict holds.
* The A0 column stays in the table unchanged. No new helper is needed: `kraj_mata` is reused, with kot read as rob.

I agree.

* Q9 · Names: concept `razlicen_kraj_mata_v2`, column `razlicen_kraj_mata_a1`. The suffix follows iteration 8’s convention of naming a new column after the step that introduces it.

I agree."""


@koncept("razlicen_kraj_mata_v2", razlaga=RAZLAGA_IT9 + "\n\n" + POJASNILA_IT9 + "\n\n" + POJASNILA_IT9_A1 + "\n\n" + POJASNILA_IT9_A1_B,
         iteracija=9)
def razlicen_kraj_mata_v2(q, c):
    """Q8 (v), Q9: obe glavni liniji se končata z matom, ki ga da reševalec (kraj_mata ni None), in natanko en matirani kralj stoji
    na sredini deske (b2–g7); kot šteje kot rob (»I count corner as the edge of the board, too«, kot pri pat_na_robu). Stolpec
    razlicen_kraj_mata_a1 (nov; stolpec razlicen_kraj_mata iz A0 ostane nespremenjen); argument za razred »različno«. POST HOC:
    različica po protiprimeru No7_90159__No7_83342."""
    a, b = kraj_mata(q["pgn"]), kraj_mata(c["pgn"])
    return a is not None and b is not None and (a == "sredina") != (b == "sredina")

# Ekspertova razlaga protiprimera No67_74394__No67_90107 (korak A2; Kuznetsovov par, No67 glavna – No67 **), dobesedno. Izpis
# celice A1 iz istega sporočila je samo v iter09_razlage.json.
POJASNILA_IT9_A2 = """Why 74394 (V. Korolkov 1937, No67 main) and 90107 (A. Troitzky 1896, No67 **) are similar:

* both have: underpromotion to a knight
* most of the moves are knight checks
* checkmate with a knight"""

# Ekspertove odločitve Q10 (s; branje Q20: nov razlog, dokler je mesto prosto), Q11 (t), Q12 (m1, h1) in Q13 (imena), dobesedno.
POJASNILA_IT9_A2_B = """* Q10 · Where the refinement goes. The argument has one reason, so two slots are free.

(s) A second reason in its own column. I read Q20’s “one of the three reasons” as one of the three slots, which allows a new reason while a slot is free; please confirm this reading. Recommended.

* Q11 · Which part of your explanation excludes row 105. Each option is coded as “not both studies have it”, the form of iteration 3’s `mat_samo_skakaci_ne_oba`. Preview of A2 on your domain:

(t) knight theme: all three bullets together, recommended

* Q12 · Definitions.

* Knight mate. (m1) The line ends in the solver’s mate and every checking piece is a knight; recommended.
* Knight underpromotion: the solver promotes to a knight at least once in the main line.
* Majority knight checks. (h1) More than half of the solver’s main-line moves give check with the knight that moved, a promotion to a knight with check included; recommended, holding for 10 of the 450 studies.

I agree with the recommendations.

Q13 · Names.

* For (t): helper `tema_skakacev`, concept `tema_skakacev_ne_oba_v1`, column `tema_skakacev_ne_oba`.
* A first column of a new reason gets no step suffix, as `enaka_vrsta_pata` at iteration 8 A3.

I agree with your recommendations."""


def _mat_s_skakacem(p: dict) -> bool:
    """Iteracija 9, korak A2, Q12 (m1): glavna linija se konča z matom, ki ga da reševalec, in vsaka figura, ki daje šah, je skakač.
    Samo končni položaj glavne linije."""
    b = _koncni(p)
    if not b.is_checkmate() or b.turn == _resevalec(p["result"]):
        return False
    sahi = list(b.checkers())
    return bool(sahi) and all(b.piece_type_at(s) == chess.KNIGHT for s in sahi)


def _podpromocija_v_skakaca(p: dict) -> bool:
    """Iteracija 9, korak A2, Q12: reševalec v glavni liniji vsaj enkrat promovira v skakača."""
    res = _resevalec(p["result"])
    return any(b.turn == res and chess.Move.from_uci(u).promotion == chess.KNIGHT
               for b, u in zip(_polozaji(p)[:-1], p["uci"]))


def _vecina_sahov_skakaca(p: dict) -> bool:
    """Iteracija 9, korak A2, Q12 (h1): več kot polovica reševalčevih potez glavne linije da šah s skakačem, ki se je premaknil
    (šteje tudi promocija v skakača s šahom). Samo poteze glavne linije."""
    res = _resevalec(p["result"])
    poz = _polozaji(p)
    poteze = [(poz[i + 1], chess.Move.from_uci(u)) for i, u in enumerate(p["uci"]) if poz[i].turn == res]
    if not poteze:
        return False
    sahi = sum(1 for b, m in poteze if b.piece_type_at(m.to_square) == chess.KNIGHT and m.to_square in b.checkers())
    return 2 * sahi > len(poteze)


def tema_skakacev(p: dict) -> bool:
    """Iteracija 9, korak A2, Q11 (t): tema skakačev — reševalec podpromovira v skakača (_podpromocija_v_skakaca), večina njegovih
    potez so šahi s skakačem (_vecina_sahov_skakaca) in glavna linija se konča z matom s skakačem (_mat_s_skakacem); vse tri
    lastnosti hkrati. POST HOC: nastalo ob protiprimeru No67_74394__No67_90107."""
    return _podpromocija_v_skakaca(p) and _vecina_sahov_skakaca(p) and _mat_s_skakacem(p)


@koncept("tema_skakacev_ne_oba_v1", razlaga=POJASNILA_IT9_A2 + "\n\n" + POJASNILA_IT9_A2_B, iteracija=9)
def tema_skakacev_ne_oba_v1(q, c):
    """Q10 (s), Q11 (t), Q13: ni res, da imata obe študiji temo skakačev (tema_skakacev); oblika kot mat_samo_skakaci_ne_oba iz
    iteracije 3. Stolpec tema_skakacev_ne_oba; drugi razlog argumenta za razred »različno«. POST HOC."""
    return not (tema_skakacev(q["pgn"]) and tema_skakacev(c["pgn"]))

# Ekspertova razlaga protiprimera No105_58381__No105_93476 (korak A3; Kuznetsovov par, No105 glavna – No105 *), dobesedno (med
# »main)« in »and« je tabulator iz sporočila). Sporočilu je bil priložen posnetek zaslona končnih položajev obeh študij v HHdb;
# izpis celice A2 iz istega sporočila je samo v iter09_razlage.json.
POJASNILA_IT9_A3 = """Why are 58381 (J. Fritz 1962 · No105 main)\tand 93476 · No105 * (export: author “unknown”, date field 1283) similar:

* the final checkmate pattern: two defender's knights are close to the king and between the king and the solver's knights (blocking the king's access to these squares)"""

# Ekspertove odločitve Q14 (r3), Q15 (g) in Q16 (imena), dobesedno.
POJASNILA_IT9_A3_B = """* Q14 · Where the reason goes.

(r3) A third reason in its own column, “not both studies end with this mate”, in the same form as reason 2. Recommended, because it is a different idea from the knight theme.

* Q15 · How to read the pattern. Every reading requires a knight mate as in Q12 (m1).

(g) self-block knight mate: at least two squares next to the mated king hold defender units of any kind

* Q16 · Names, for (r3) with (g): helper `mat_skakaca_s_samoblokado`, concept `mat_skakaca_s_samoblokado_ne_oba_v1`, column `mat_skakaca_s_samoblokado_ne_oba`. A first column of a new reason gets no suffix.

I agree."""


def mat_skakaca_s_samoblokado(p: dict) -> bool:
    """Iteracija 9, korak A3, Q15 (g): glavna linija se konča z matom s skakačem (_mat_s_skakacem, Q12 m1), na vsaj dveh poljih ob
    matiranem kralju pa stojijo branilčeve enote — figure ali kmetje (_samoblokade iz iteracije 6, Q1 c). Samo končni položaj glavne
    linije. POST HOC: nastalo ob protiprimeru No105_58381__No105_93476."""
    if not _mat_s_skakacem(p):
        return False
    return len(_samoblokade(_koncni(p), not _resevalec(p["result"]))) >= 2


@koncept("mat_skakaca_s_samoblokado_ne_oba_v1", razlaga=POJASNILA_IT9_A3 + "\n\n" + POJASNILA_IT9_A3_B, iteracija=9)
def mat_skakaca_s_samoblokado_ne_oba_v1(q, c):
    """Q14 (r3), Q15 (g), Q16: ni res, da se obe študiji končata z matom skakača s samoblokado (mat_skakaca_s_samoblokado); oblika
    kot tema_skakacev_ne_oba. Stolpec mat_skakaca_s_samoblokado_ne_oba; tretji razlog argumenta za razred »različno«. POST HOC."""
    return not (mat_skakaca_s_samoblokado(q["pgn"]) and mat_skakaca_s_samoblokado(c["pgn"]))


# ------------------------------------------------------------------ iteracija 10 (kritični primer No26_84689__No127_70148)

# Ekspertova razlaga kritičnega primera (vrstica 285, No26 glavna – No127 *; konstruiran negativ z oznako »različno«),
# dobesedno, od vprašanja Q1 dalje. Vrstica »PAR … razred: različno« na začetku sporočila je prilepljen izpis celice in je samo
# v iter10_razlage.json.
RAZLAGA_IT10 = """* Q1 · Verdict on row 285. Are 84689 (No26 main, R. Reti 1922) and 70148 (No127 *, M. Havel 1944) similar or different, and why?

different
I'll start with a broad and obvious reason.
84689: rook vs. pawn - one pawn
70148: rook vs. two pawns"""

# Ekspertove odločitve Q3 (d), Q4 (p1), Q5 (imena) in izid preverjanja s knjigo (Q2), dobesedno. Q3 je pozneje zožil Q6 (a2).
POJASNILA_IT10 = """* Q3 · Which pairs count as “different number of pawns”. Every option uses the start position of both main lines and the defender’s pawns.

(d) the defender has only pawns
This is how it was meant: the solver has only one rook and the defender has only pawns.

* Q4 · Which pawns are counted. In your two studies only the defender has pawns, so the choice only matters for the broader options.

(p1) the defender’s pawns. Recommended.

* Q5 · Names.

I agree with suggested names.

* Q2 · Book check. Both studies carry `<main>` and now come up for a verdict. In iteration 9, 80149 stayed off the list only because it was not judged.

I checked the studies in the Kuznetsov book:
84689: 3... Kc4 is the main line in the book, as in our example. The "<main>" line can be ignored.
70148: 1... a2 is the main line in the book. So we can't ignore "<main>" line. However, in this study both lines are symmetric, the solution is the same - just on the other wing. So 70148 is a valid example."""

# Ekspertova odločitev Q6 (a2) in njegovo vprašanje o času presoje materiala, dobesedno. Sporočilu je bil priložen posnetek zaslona
# študij 87165 in 90396 v HHdb (90396 po 2.Kxc3).
POJASNILA_IT10_B = """* Q6 · What the reason requires of the solver

The most broad to what I meant is this: (a2) the solver’s only piece is one rook, own pawns allowed

However, taking a look at 
"Row 30 is 87165 (No19 main, R vs 2 pawns) – 90396 (No19 *, R+P vs 3 pawns), a Kuznetsov pair."
immediately, I have one question:

* do we need to have material assessment at the beginning of the study?
* or can we say *at any point* in the study?

As you can see in the screenshot, 90396 reaches K+R vs. K+PP after the solver's second move."""

# Ekspertova odločitev Q7 (s: izhodišče) s ponovitvijo Q6 (a2), dobesedno. Sporočilu je bil priložen posnetek položaja 90396 po 2.Kxc3.
POJASNILA_IT10_C = """* The argument that removes row 30, “90396 also reaches R vs two pawns”, also removes row 285, because 70148 also reaches R vs one pawn.

I understand, that's a valid argument.
So it has to be (s) at the start. For the initial argument, I would go for:
(a2) the solver’s only piece is one rook, own pawns allowed"""


def st_kmetov_branilca(p: dict) -> int:
    """Iteracija 10, Q4 (p1), Q7 (s): število branilčevih kmetov v izhodišču glavne linije."""
    return len(chess.Board(p["fen"]).pieces(chess.PAWN, not _resevalec(p["result"])))


def samo_kmetje_branilca(p: dict) -> bool:
    """Iteracija 10, Q3, Q7 (s): branilec ima v izhodišču glavne linije poleg kralja samo kmete (vsaj enega) in nobene figure
    (D, T, L, S)."""
    b = chess.Board(p["fen"])
    branilec = not _resevalec(p["result"])
    return (sum(len(b.pieces(t, branilec)) for t in FIGURE_UJETE) == 0
            and len(b.pieces(chess.PAWN, branilec)) >= 1)


def _ena_trdnjava_resevalca(p: dict) -> bool:
    """Iteracija 10, Q6 (a2), Q7 (s): edina reševalčeva figura (D, T, L, S) v izhodišču glavne linije je ena trdnjava; reševalčevi
    kmetje so dovoljeni."""
    b = chess.Board(p["fen"])
    res = _resevalec(p["result"])
    return len(b.pieces(chess.ROOK, res)) == 1 and sum(len(b.pieces(t, res)) for t in FIGURE_UJETE) == 1


def trdnjava_proti_kmetom(p: dict) -> bool:
    """Iteracija 10, Q6 (a2), Q7 (s): trdnjava proti kmetom v izhodišču glavne linije — reševalčeva edina figura je ena trdnjava
    (lastni kmetje dovoljeni), branilec ima samo kmete. POST HOC: med 450 velja za 8 študij (brez reševalčevih kmetov za 4)."""
    return _ena_trdnjava_resevalca(p) and samo_kmetje_branilca(p)


@koncept("razlicno_stevilo_kmetov_v1",
         razlaga=RAZLAGA_IT10 + "\n\n" + POJASNILA_IT10 + "\n\n" + POJASNILA_IT10_B + "\n\n" + POJASNILA_IT10_C, iteracija=10)
def razlicno_stevilo_kmetov_v1(q, c):
    """Q3, Q4 (p1), Q5, Q6 (a2), Q7 (s): v izhodišču obeh glavnih linij je trdnjava proti kmetom (trdnjava_proti_kmetom), število
    branilčevih kmetov (st_kmetov_branilca) pa se razlikuje. Stolpec razlicno_stevilo_kmetov; argument za razred »različno«.
    POST HOC."""
    return (trdnjava_proti_kmetom(q["pgn"]) and trdnjava_proti_kmetom(c["pgn"])
            and st_kmetov_branilca(q["pgn"]) != st_kmetov_branilca(c["pgn"]))

# Ekspertova razlaga protiprimera No19_87165__No19_90396 (korak A1; Kuznetsovov par, No19 glavna – No19 *), dobesedno. Izpis celice
# A0 in vrstica »PAR … razred: podobno« iz istega sporočila sta samo v iter10_razlage.json.
POJASNILA_IT10_A1 = """I agree that they are similar: in the final position, solver's rook vs. defender's queen wins - and they are the only pieces on the board (not counting pawns)."""

# Ekspertove odločitve Q9 (r2), Q10 (q2), Q11 (imena) po »So all recommended« in izid preverjanja 90396 s knjigo (Q8), dobesedno.
POJASNILA_IT10_A1_B = """* Q9 · Where the reason goes.

(r2) a second reason in its own column, in the form “not both studies end with rook against queen”, like `tema_skakacev_ne_oba` in iteration 9. Recommended, because it is a separate idea: final material, while reason 1 is starting material.

* Q10 · Reading. Each option counts only the final position of the main line, pawns not counted.

(q2) as (q1), and the solver wins (your “rook vs. queen wins”)

* Q11 · Names for (r2) with (q2). Helper `trdnjava_proti_dami_na_koncu`, concept `trdnjava_proti_dami_ne_oba_v1`, column `trdnjava_proti_dami_ne_oba`. As in iteration 9, the first column of a new reason gets no suffix.

I agree.

So all recommended.

* Decision: Q8, does the book play 1…dxc6 or 1…c2 in 90396?

1…dxc6 - so the same move as in our example"""


def trdnjava_proti_dami_na_koncu(p: dict) -> bool:
    """Iteracija 10, korak A1, Q10 (q2): reševalec zmaga, v končnem položaju glavne linije pa je njegova edina figura (D, T, L, S) ena
    trdnjava, branilčeva edina figura pa ena dama; kmetje se ne štejejo. Samo končni položaj glavne linije in izid. POST HOC: nastalo ob
    protiprimeru No19_87165__No19_90396; med 450 velja za 87165, 90396 (No19 glavna, *) in 36970 (No72 **)."""
    if p["result"] == "1/2-1/2":
        return False
    b = _koncni(p)
    res = _resevalec(p["result"])
    figure = lambda stran: sorted(t for t in FIGURE_UJETE for _ in b.pieces(t, stran))
    return figure(res) == [chess.ROOK] and figure(not res) == [chess.QUEEN]


@koncept("trdnjava_proti_dami_ne_oba_v1", razlaga=POJASNILA_IT10_A1 + "\n\n" + POJASNILA_IT10_A1_B, iteracija=10)
def trdnjava_proti_dami_ne_oba_v1(q, c):
    """Q9 (r2), Q10 (q2), Q11: ni res, da se obe študiji končata s trdnjavo proti dami (trdnjava_proti_dami_na_koncu); oblika kot
    tema_skakacev_ne_oba iz iteracije 9. Stolpec trdnjava_proti_dami_ne_oba; drugi razlog argumenta za razred »različno«. POST HOC."""
    return not (trdnjava_proti_dami_na_koncu(q["pgn"]) and trdnjava_proti_dami_na_koncu(c["pgn"]))
