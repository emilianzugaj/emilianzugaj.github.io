# Dynamiczny, probabilistyczny podział budżetu reklam na Facebooku

Skrypt (Python, bez zewnętrznych bibliotek) codziennie dzieli budżet między reklamy tak, żeby
zmaksymalizować łączny zysk, a nie wynik pojedynczego posta. Opcjonalnie wycenia też zasięg
budowany na przyszłość (nowe osoby, które zobaczyły markę i kupią później).

## Jak to działa

1. **Niepewność zamiast średniej.** Dla każdej reklamy skrypt trzyma rozkład Beta konwersji
   (zakupy na wyświetlenie). Mało danych = szeroki rozkład, więc nowa reklama nadal dostaje szansę.
2. **Thompson sampling.** Każdego dnia losuje jedną wiarygodną konwersję dla każdej reklamy.
   Reklamy, które naprawdę działają, wygrywają częściej; słabe tracą budżet stopniowo, nie od razu.
3. **Malejące przychody.** Z dziennych danych każdej reklamy dopasowuje krzywą nasycenia:
   im więcej pieniędzy w jedną reklamę, tym droższe kolejne wyświetlenia.
4. **Budżet w porcjach po 5 zł.** Każda porcja idzie tam, gdzie da największy przyrost:
   `marża ze sprzedaży + wartość zasięgu × nowi odbiorcy − koszt`. Gdy żadna porcja się nie
   zwraca, skrypt przestaje wydawać.
5. **Pierwszy tydzień = nauka.** Każda reklama ma 15 zł dziennie, żeby jeden pechowy dzień jej nie skreślił.
6. **Raport ryzyka.** Dla planu na jutro podaje P(zysk) - prawdopodobieństwo, że reklama na siebie zarobi.

Suwak `--reach-value` (zł za 1000 nowych odbiorców) decyduje, ile zysku dziś oddać za zasięg jutro.
Przy 0 skrypt liczy czysty zysk.

## Wynik (symulacja, 30 dni, 300 zł/dzień, średnia z 8 miesięcy)

| Strategia | Zysk | Nowy zasięg |
|---|---|---|
| Równy podział | 9 677 zł | 254 043 |
| Thompson, tylko zysk | 11 658 zł (+20%) | 266 362 |
| Thompson, zasięg 15 zł/1000 | 11 143 zł (+15%) | 281 067 (+11%) |

Symulowany rynek ma 5 reklam o ukrytych parametrach (bestseller, tani zasięg, premium z szybkim
nasyceniem, słaba, stabilna). Skrypt ich nie zna; uczy się tylko z wyników dnia.

## Użycie

```
python budget.py simulate                         # porównanie strategii
python budget.py simulate --reach-value 40        # mocniej cenimy zasięg
python budget.py plan example.csv --budget 200    # plan na jutro z prawdziwych danych
python budget.py check                            # test: Thompson > równy podział, zasięg rośnie
```

`plan` czyta eksport z Menedżera reklam (sumy z ostatnich 14 dni; kolumny
`ad,spend,impressions,reach,purchases,revenue`) i wypisuje budżet na jutro, P(zysk),
oczekiwany zysk i nowy zasięg dla każdej reklamy.

## Następny krok we wdrożeniu

Odczyt statystyk i zmiana budżetów przez Facebook Marketing API (Insights + budżet zestawu
reklam), uruchamiane raz dziennie z n8n lub crona; zmiany powyżej progu idą najpierw do akceptacji
człowieka.
