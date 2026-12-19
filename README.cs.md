# EXCISE

[English](README.md) · **Čeština**

**EXCISE zmenšuje velké jazykové modely tím, že z nich odstraní celé experty, které dokážou zastoupit jiní experti.**

Z modelu Qwen3.5-35B-A3B odstraní **64 z 256 expertů v každé vrstvě** (25 %, asi 8 z jeho 35 miliard parametrů) a průměrná úspěšnost v benchmarcích klesne jen o **0,24 %**. Načtení, měření a výběr trvá asi **80 sekund** na jedné grafické kartě H200. Zbylých expertů se nijak nedotkne.

EXCISE vznikl jako replikace metody [RAZOR](https://arxiv.org/abs/2609.30465). Její krok výběru jsme pak nahradili vlastním, který ji při 25 % překonává.

## 1. Co je Mixture of Experts?

Jazykový model je program, který dostane text a hádá, co bude dál. Obsahuje miliardy čísel, kterým se říká **parametry**. Nikdo je nepsal ručně, vznikly při **tréninku**: model hádal další slova v obrovském množství textů a po každé chybě se parametry trochu upravily.

Výpočet probíhá v krocích za sebou, kterým se říká **vrstvy**. Výstup jedné vrstvy je vstupem další, jako v pipeline. Qwen3.5-35B-A3B jich má 40.

Model typu Mixture of Experts (MoE, „směs expertů“) má v každé vrstvě místo jednoho velkého výpočtu mnoho malých. Říká se jim **experti** a každý má vlastní parametry. Pro každé slovo se spustí jen někteří. Vybírá je **router**, podobně jako load balancer vybírá servery, jen podle obsahu požadavku.

![Router oboduje všechny experty, výstup tvoří ti nejlepší a sdílený expert](docs/images/01_moe.cs.svg)

Model píše text po tokenech (token je slovo nebo jeho část). Na obrázku už má napsáno „Na okně sedí **kočka**“ a hledá, co bude dál.

V každé vrstvě se s tokenem „kočka“ stane toto:

1. **Router** dá každému expertovi skóre.
2. Spustí se jen **experti s nejlepším skóre**. Čím vyšší skóre, tím větší vliv na výsledek.
3. **Sdílený expert** běží pro každý token.
4. Jejich výstupy se **sečtou** a pokračují do další vrstvy.

Obrázek je zjednodušený. Qwen3.5-35B-A3B vybírá v každé ze 40 vrstev **8 nejlepších z 256** expertů a k nim přidá jednoho sdíleného.

**V čem je problém:** najednou běží jen 8 expertů, ale v paměti musí být všech 256. Nesou asi 32 z 35 miliard parametrů modelu.

## 2. Jak router vybírá experty?

Pomocí jednoho **matrix multiplication**:

![Matrix routeru vynásobený vektorem tokenu dá skóre každého experta](docs/images/02_router.cs.svg)

1. **Token je pole 2048 čísel** (vektor). Každá vrstva tato čísla upraví podle předchozích slov, takže „koruna“ jako peníze a „koruna“ stromu skončí s jinými čísly.
2. **Router je matrix 256 × 2048 parametrů.** Každý řádek patří jednomu expertovi.
3. **Matrix × vektor = 256 skóre**, jedno pro každého experta. Softmax z nich udělá podíly, které dávají dohromady 100 %.
4. **Spustí se 8 expertů s nejvyšším skóre** (na obrázku 3). Jejich podíly se přepočítají, aby těchto 8 dávalo opět dohromady 100 %. To jsou **váhy**, které určují, jak moc se výstup každého experta počítá.

Důležité je i zbytek pořadí. **Devátý nejlepší expert** čeká na řadě a na tom EXCISE staví.

<details>
<summary>Vyhrají i u jiných tokenů stejní experti?</summary>

Ne nutně. Jiný token se podobá jiným řádkům, takže vyhrají jiní experti. Na velkém množství textu jsou někteří experti vybíráni často, jiní zřídka.

</details>

## 3. Co odstraňujeme?

**Celé experty.** S expertem zmizí všechny jeho parametry i jeho řádek v matrixu routeru, takže ho router už nemůže vybrat:

![Odstranění celých expertů smaže jejich parametry i jejich řádky v routeru](docs/images/03_experts.cs.svg)

Parametry se opravdu smažou, nejsou jen vyplněné nulami. Výsledkem je obyčejný model se stejnou architekturou, jen má v každé vrstvě 192 expertů místo 256. Načte se a běží stejným kódem jako původní.

Nic jiného se nemění: zbylí experti, sdílený expert, attention i zbylé řádky routeru si nechají přesně své hodnoty.

<details>
<summary>Čím se to liší od SHEAR?</summary>

SHEAR nechá všechny experty a každého zúží. EXCISE nechá zbylé experty celé a ostatní smaže. EXCISE je hrubší, ale menší model běží se standardními kernely a zbylé váhy není potřeba opravovat.

</details>

<details>
<summary>Proč 25 %?</summary>

Je to výchozí hodnota, kterou můžete změnit. Při 25 % zůstane model blízko původnímu. Při 40 % už jsou ztráty jasně vidět (viz kapitola 9).

</details>

<details>
<summary>Přijde každá vrstva o stejný počet expertů?</summary>

Ano, o 64 v každé ze 40 vrstev. Různý počet pro každou vrstvu je jeden z nápadů, které jsme ještě nezkusili.

</details>

## 4. Co se stane s tokeny, které odstraněného experta používaly?

Router dál vybírá 8 nejlepších expertů, jen ze zbylých. **Nastoupí další nejlepší expert** a váhy se znovu přepočítají na 100 %:

![Když expert zmizí, nastoupí další nejlepší](docs/images/04_refill.cs.svg)

Ve zmenšeném modelu se to děje samo, bez jakéhokoli dalšího kódu. Výběr s tím ale musí počítat, protože výsledek záleží na tom, jak dobrý je náhradník.

**Tohle je nejdůležitější detail celé metody.** Bez náhradníka zhorší skóre RAZORu GSM8K (slovní úlohy z matematiky) o 14,6 %. S náhradníkem zůstane GSM8K na původní úrovni.

## 5. Které experty lze odstranit?

Necháme model pracovat a sledujeme, co dělá. Pustíme do něj **texty a prompty z 8 oblastí**, kterým říkáme **kalibrační data**. Je to jako profiler: pustíme program na typických vstupech a měříme, co opravdu používá.

U každého experta se ptáme: **jak moc by se změnil výstup vrstvy, kdyby expert zmizel a router místo něj použil dalšího nejlepšího?**

- **Velká změna:** expert dělá něco, co nikdo jiný, takže ho necháme.
- **Malá změna:** jiní experti říkají skoro totéž, takže ho odstraníme.

![Expert B říká skoro totéž co expert A, expert C je jedinečný](docs/images/05_replaceable.cs.svg)

<details>
<summary>Jaké datasety používáme?</summary>

Stejnou kalibrační sadu `extended` jako SHEAR, uloženou na volume `shear-cache`. EXCISE z každé oblasti použije první polovinu, celkem 852 000 tokenů.

| Oblast | Dataset |
|---|---|
| Obecný text | WikiText-2 |
| Více jazyků | Aya |
| Znalosti | pomocná trénovací sada MMLU |
| Uvažování | GSM8K, MathQA |
| Matematika | MATH |
| Kód | MBPP |
| Přírodní vědy | SciQ |
| Dialog | UltraChat 200k |

Ke kalibraci používáme jen trénovací data. Kvalitu měříme na oddělených testovacích datech.

</details>

<details>
<summary>Proč prostě neodstranit nejméně používané experty?</summary>

Zkusili jsme to. Odstranění 64 nejméně používaných expertů v každé vrstvě zhorší průměrnou úspěšnost o 9,5 % a GSM8K o 45 %. Zřídka používaný expert může být jediný, kdo určité tokeny zvládá dobře.

</details>

## 6. Jak to změříme rychle?

Zkoušet každé odstranění a znovu spouštět model by trvalo dny. Místo toho **jeden forward pass zaznamená vše, co je potřeba k přesnému výpočtu dopadu jakéhokoli odstranění**.

![Jeden průchod zaznamená, jak se výstupy 16 nejlepších expertů překrývají](docs/images/06_statistics.cs.svg)

Pro každý token v každé vrstvě:

1. Router seřadí experty. Vezmeme **16 nejlepších**: 8, kteří opravdu běží, a 8 dalších v pořadí.
2. Všech 16 expertů zpracuje token a spočítáme jejich výstupy.
3. Vlastní Triton kernel spočítá **Gram matrix** těchto 16 výstupů: 16 × 16 čísel, která říkají, jak podobné jsou výstupy každé dvojice.
4. Stejný kernel zároveň sečte 8 skutečných výstupů, takže model běží přesně jako dřív a další vrstva vidí původní hodnoty.

Ukládáme jen čísla 16 expertů, jejich podíly z routeru a Gram matrix, asi 1 KiB na token a vrstvu.

**Proč to stačí?** Výstup vrstvy je vážený součet výstupů expertů. Každé odstranění mění jen váhy: odstraněný expert dostane 0, náhradník dostane svůj podíl a vše se přepočítá. Změnu výstupu proto lze spočítat jen z Gram matrixu, bez dalšího spouštění expertů.

<details>
<summary>Vzorec</summary>

Pro jeden token označme `o₁ … o₁₆` výstupy jeho 16 nejlepších expertů a `w` původní váhy (nenulové jen pro prvních 8). Výstup expertů ve vrstvě je `y = Σ wᵢ oᵢ`. Po odstranění router vytvoří nové váhy `w′` a platí

```
‖y − y′‖² = ‖Σ (wᵢ − w′ᵢ) oᵢ‖² = (w − w′)ᵀ G (w − w′),   kde G = O Oᵀ je Gram matrix
```

Je to přesné, ne odhad. Relativní chyba vrstvy je součet `‖y − y′‖²` přes všechny tokeny vydělený součtem `‖y‖²`.

</details>

<details>
<summary>Proč je průchod tak rychlý?</summary>

- 16 expertů všech tokenů běží jako dvě grouped matrix multiplications (`torch._grouped_mm`): tokeny se seřadí podle expertů a každý expert zpracuje celou svou skupinu najednou.
- Triton kernel počítá aktivaci SwiGLU mezi oběma násobeními.
- Druhý Triton kernel přečte 16 výstupů každého tokenu jen jednou a vytvoří z nich Gram matrix i běžný výstup vrstvy, ve fp32.

Průchod přes 852 000 tokenů trvá na H200 **30 sekund**. Ve špičce zabere 138 GiB paměti, blízko limitu grafické karty.

</details>

<details>
<summary>Proč 16 a ne všech 256 expertů?</summary>

Token může ovlivnit jen expert z jeho nejlepších 8 a náhradník může přijít jen z míst těsně pod nimi. Se 16 zaznamenanými experty lze tokenu odebrat až 8 expertů, než seznam dojde. To stačí i při 40 %.

</details>

## 7. Které experty odstraníme?

Tady se EXCISE liší od RAZORu.

**RAZOR** hodnotí každého experta zvlášť: jak velká by byla chyba, kdyby se z plného modelu odstranil jen tento jeden expert. Pak skóre seřadí a odstraní 64 nejnižších.

**EXCISE** odstraňuje experty **po jednom**. Po každém odstranění spočítá skóre znovu, s ohledem na experty, kteří už zmizeli:

![RAZOR hodnotí experty každého zvlášť, EXCISE je odstraňuje po jednom](docs/images/07_selection.cs.svg)

Proč na tom záleží: dva experti mohou být **dvojčata**, která říkají skoro totéž. Každý zvlášť vypadá nahraditelně, protože ho ten druhý zastoupí. RAZOR proto odstraní oba a jejich práce se ztratí. EXCISE odstraní jednoho, přepočítá, zjistí, že druhý se stal důležitým, a nechá ho.

| | RAZOR | EXCISE |
|---|---|---|
| **Co se hodnotí** | Každý expert zvlášť, v plném modelu | Chyba navíc po odstranění experta, s ohledem na už odstraněné |
| **Jak se experti vybírají** | Jednou ohodnotit, seřadit, odstranit 64 nejnižších | Odstraňovat po jednom, po každém přepočítat |
| **Vztahy mezi experty** | Ignoruje je; sám článek přiznává, že skóre se nesčítají | Započítané přesně |
| **Náhradník** | Vždy devátý nejlepší, i když byl sám odstraněn | Nejlepší expert, který zůstal, přesně jak bude routovat zmenšený model |
| **Cíl** | Pořadí | Přímo nejmenší celková chyba výstupu na kalibračních datech |

<details>
<summary>Není přepočítávání po každém odstranění pomalé?</summary>

Není. Odstranění experta změní jen tokeny, které ho měly mezi svými 16 nejlepšími, asi 3 % všech tokenů. Přepočítají se jen ty. Celý výběr pro všech 40 vrstev trvá **5–8 sekund**.

</details>

### Vzácní a častí experti

Celková chyba zvýhodňuje odstranění expertů, které používá málo tokenů: i když každý z nich hodně ztratí, je jich málo. Parametr **α** určuje, jak moc takové experty chráníme:

![α určuje, jak moc chráníme zřídka používané experty](docs/images/08_alpha.cs.svg)

- **α = 0:** počítá se celková chyba. Vzácní experti jdou první.
- **α = 1:** počítá se chyba na token. Vzácní, ale důležití experti jsou chránění.
- **α = 0,25** byl v našich experimentech nejlepší kompromis.

<details>
<summary>Co dalšího jsme zkusili?</summary>

Zkusili jsme dát tokenům v chybě různou váhu, aby tokeny s malým výstupem počítaly víc:

- **Váhy podle odmocniny:** zhruba stejné jako stejné váhy (−0,76 % průměrné úspěšnosti).
- **Relativní váhy**, kdy se chyba každého tokenu vydělí velikostí jeho výstupu: GSM8K klesne o 77 %. Nejlépe fungují stejné váhy pro všechny tokeny.

</details>

## 8. Celý postup

![Načtení, měření, výběr, odstranění a hodnocení](docs/images/09_steps.cs.svg)

1. **Načtení** modelu z Modal volume (43 s).
2. **Měření:** jeden forward pass přes kalibrační data (30 s).
3. **Výběr:** 64 expertů v každé vrstvě (6 s).
4. **Odstranění:** smazání jejich parametrů a řádků routeru.
5. **Hodnocení:** benchmarky a perplexita (asi 7 minut).

Žádný krok nic netrénuje a žádná zbylá váha se nemění.

## 9. Jak dobrý je výsledek?

EXCISE jsme porovnali s jinými způsoby výběru expertů. Všechny odstraňují 25 % expertů ze stejného modelu se stejnými kalibračními daty:

![Pokles průměrné úspěšnosti po odstranění 25 % expertů](docs/images/10_results.cs.svg)

**Průměrná úspěšnost** je průměr ze 7 benchmarků: ARC-Challenge, ARC-Easy, PIQA, HellaSwag, WinoGrande, MMLU a GSM8K. **Perplexita** říká, jak moc si model není jistý dalším slovem. Nižší je lepší, takže malý nárůst znamená malou ztrátu kvality.

Nejlepší nastavení podrobně:

![EXCISE s α = 0,25: změna úspěšnosti a nárůst perplexity](docs/images/11_benchmarks.cs.svg)

<details>
<summary>Všechny výsledky při 25 %</summary>

Změny oproti původnímu modelu. „Chyba vrstvy“ je relativní chyba výstupu expertů na kalibračních datech, zprůměrovaná přes vrstvy.

| Metoda | Průměrná úspěšnost | GSM8K | MMLU | Perplexita, obecný text | Perplexita, více jazyků | Chyba vrstvy |
|---|---|---|---|---|---|---|
| Původní model | 0,782 | 0,876 | 0,833 | 6,80 | 6,21 | — |
| REAP | −11,1 % | −59,4 % | −9,4 % | +12,7 % | +9,0 % | 0,093 |
| Četnost použití | −9,47 % | −45,2 % | −9,16 % | +5,8 % | +9,8 % | 0,062 |
| RAZOR bez náhradníka | −2,99 % | −14,6 % | −6,42 % | +6,7 % | +7,5 % | 0,069 |
| RAZOR (naše replikace) | −1,05 % | +0,5 % | −4,53 % | +6,9 % | +8,0 % | 0,071 |
| EXCISE, α = 0 | −0,78 % | +2,3 % | −5,37 % | +3,1 % | +8,6 % | 0,041 |
| EXCISE, α = 0,5 | −2,54 % | −11,0 % | **−3,26 %** | **+3,0 %** | +8,4 % | 0,044 |
| **EXCISE, α = 0,25** | **−0,24 %** | **+3,65 %** | −4,21 % | +3,2 % | **+8,0 %** | 0,042 |

</details>

- **Při 25 % zůstane model velmi blízko původnímu.** ARC, PIQA, HellaSwag a WinoGrande se liší nejvýše asi o 1,6 % a GSM8K je dokonce o něco lepší.
- **Zbylé ztráty jsou v MMLU** (−4,2 %) **a ve vícejazyčném textu** (+8 % perplexity). Tam ztrácí nejvíc každá metoda.
- **REAP**, široce používaná metoda, se v GSM8K zhroutí (−59 %) už při 25 %.
- **Každé nastavení vyměňuje uvažování za znalosti.** α = 0,5 ztratí nejméně v MMLU, ale 11 % v GSM8K.

### A co 40 %?

Při 40 % (102 z 256 expertů v každé vrstvě) rostou ztráty u všech metod a EXCISE už nevyhrává:

![Odstraněno 40 % expertů: RAZOR proti EXCISE](docs/images/12_ratio40.cs.svg)

EXCISE pořád mnohem lépe napodobí původní výstup každé vrstvy (chyba vrstvy 0,103 proti 0,185 u RAZORu) a má nižší perplexitu. Přesto RAZOR v benchmarcích vyhrává, protože udrží GSM8K. Při tomto poměru už napodobení výstupu vrstvy na převážně obyčejném textu neodpovídá schopnosti uvažovat. MMLU klesne o 10 % i víc u každé metody.

<details>
<summary>Co by mohlo pomoct při 40 % (zatím nezkoušeno)</summary>

1. **Měřit každou vrstvu na už zmenšeném modelu**, jako to dělá SHEAR, aby pozdější vrstvy chyby předchozích opravovaly, místo aby je sčítaly.
2. **Opravit zbylé experty** výpočtem v uzavřeném tvaru, aby převzali práci odstraněných.
3. **Víc uvažování a chatu v kalibračních datech**, jako v článku RAZOR. Současná sada je převážně obyčejný text.
4. **Krátce dotrénovat jen router** ([Router KD](https://arxiv.org/abs/2603.02217) uvádí asi 2 hodiny na podobném modelu Qwen).
5. **Různý počet odstraněných expertů v každé vrstvě.**

</details>

### Omezení

- **Vyzkoušeno jen na jednom modelu**, Qwen3.5-35B-A3B. Článek RAZOR používal Qwen3.6-35B-A3B, takže jeho čísla nejsou s našimi přímo srovnatelná.
- **Jeden běh na nastavení** s 500 otázkami na benchmark (250 u GSM8K, 20 na předmět MMLU). Rozdíly pod asi 1 % mohou být šum.
- **50 % jsme nezkoušeli.**

## 10. Spuštění

Potřebujete [uv](https://docs.astral.sh/uv/) a účet na [Modalu](https://modal.com), kde běží grafická karta. EXCISE čte model a kalibrační data z volume `shear-cache`, takže ho nejdřív připravte pomocí `prefetch_assets` ze SHEAR. Výsledky se ukládají na volume `excise-results`.

```sh
# 1. Kontrola statistických kernelů proti původnímu modelu
uv run modal run modal_app.py::verify

# 2. Výběr expertů pro více nastavení v jednom průchodu, pak hodnocení každého na vlastní GPU
uv run modal run modal_app.py::sweep --configurations '[
  {"method": "greedy", "ratio": 0.25, "alpha": 0.25},
  {"method": "razor", "ratio": 0.25}
]'

# 3. Zmenšení a hodnocení jednoho modelu, volitelně i uložení
uv run modal run modal_app.py::prune_model --method greedy --ratio 0.25 --export
```

Dostupné metody: `greedy` (EXCISE), `razor`, `loo` (RAZOR bez náhradníka), `reap` a `frequency`. Metoda `greedy` přijímá také `alpha` a `weighting` (`uniform`, `sqrt` nebo `relative`). `prune_model` zatím `alpha` nepřijímá, takže pro α = 0,25 použijte `sweep`.

Výsledek původního modelu se spočítá jednou a pak se znovu používá. Výsledky výše jsou změřené pomocí lm-eval. Pro jejich přesné zopakování zadejte stejné limity úloh:

```sh
uv run modal run modal_app.py::sweep --configurations '[{"method": "greedy", "ratio": 0.25, "alpha": 0.25}]' \
  --limits '{"arc_challenge": 500, "arc_easy": 500, "piqa": 500, "hellaswag": 500, "winogrande": 500, "mmlu": 20, "gsm8k": 250}'
```

Bez `--limits` použije hodnocení rychlejší cestu, která přímo vyhodnotí předem tokenizované požadavky benchmarků (`excise/benchmarks.py`, připravené jednou pomocí `modal_app.py::prepare_benchmarks`). Proti lm-eval zatím ověřená není, takže její výsledky porovnávejte jen s výsledkem původního modelu změřeným stejně.

Vybraní experti se ukládají do `selections/`, výsledky do `evaluations/` a exportované modely do `models/` na volume `excise-results`.
