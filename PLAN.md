# Plan projektu: wirtualny inżynier wyścigowy (Assetto Corsa, Monza)

**Cel:** zebrać własną telemetrię z Assetto Corsa, oczyścić ją w `pandas`, przeanalizować wizualnie i wytrenować modele ML, które przewidują czas okrążenia oraz wskazują kierowcy, gdzie dokładnie traci czas na torze.

**Harmonogram:** ok. 5–6 tygodni (z zapasem na rozbudowę, dashboard i pracę pisemną).

> [!IMPORTANT]
> Każdy etap kończy się **punktem kontrolnym**, czyli konkretną rzeczą, która ma działać. Każdy etap sam w sobie to gotowy element do pokazania prowadzącemu.

```mermaid
flowchart LR
    E0["0. Przygotowanie ✅"] --> E1["1. Logger telemetrii ✅"]
    E1 --> E2["2. Zbieranie danych ✅"]
    E2 --> E3["3. Czyszczenie (pandas) ✅"]
    E3 --> E4["4. Analiza i wykresy ✅"]
    E4 --> E5["5. Modele ML + Inżynier ✅"]
    E5 --> E55["5.5 Optymalizacja & Detekcja 🚧"]
    E55 --> E6["6. Streamlit & Prezentacja 📋"]
```

---

## Etap 0: przygotowanie ✅ (UKOŃCZONE)

- Stała konfiguracja w Content Manager: **Ferrari 488 GT3**, tor **Monza**, stałe warunki (`tyre blankets`, idealne warunki toru).
- Środowisko Python (`env`), repozytorium Git i struktura folderów (`src/data/raw/`, `src/clean/`, `src/data/processed/`, `src/ml/`).
- Zainstalowane biblioteki: `pandas`, `numpy`, `pyarrow`, `matplotlib`, `seaborn`, `scikit-learn`, `mljar-supervised`.

---

## Etap 1: logger telemetrii ✅ (UKOŃCZONE)

- **Plik:** `src/data/raw/rawData.py` (oraz pomocniczy `src/data/raw/converter.py`).
- Odczyt pamięci współdzielonej Windows (`mmap` + `ctypes`, bloki `Local\acpmf_physics` oraz `Local\acpmf_graphics`) z wyrównaniem bajtów `_pack_ = 4` (zgodność z `#pragma pack(4)` w C++).
- Częstotliwość próbkowania `~60 Hz`, deduplikacja klatek po `packetId`, filtrowanie aktywnej jazdy (`status == 2` i `isInPit == 0`).
- Zapisywane pola: `gas`, `brake`, `steerAngle`, `speedKmh`, `gear`, `rpms`, `accG_x/y/z`, `numberOfTyresOut`, `normalizedCarPosition`, `completedLaps`, `iCurrentTime`, `iLastTime`, `iBestTime`, `carCoordinates_x/y/z`.
- Automatyczny zapis do `.parquet` po każdym ukończonym okrążeniu i przy `KeyboardInterrupt`.

---

## Etap 2: zbieranie danych ✅ (UKOŃCZONE)

- Zebrano **4 pełne sesje jazdy** (`src/data/raw/*.parquet`): łącznie **54 pełne okrążenia**, z czego **32 okrążenia w 100% czyste** (czasy od `113.577 s` w sesji 4/okr. 12 do `120.618 s` w sesji 3/okr. 9).

---

## Etap 3: czyszczenie i normalizacja w `pandas` ✅ (UKOŃCZONE)

- **Plik:** `src/clean/cleanData.ipynb` → wynik: `src/data/processed/clean_telemetry.parquet` (`32 000 wierszy`).
- Połączenie 4 sesji (`session` `1..4`), usunięcie okrążeń wyjazdowych (`completedLaps == 0`) i niedokończonych.
- Filtracja anomalii: wyjazd poza tor (`max_tyres <= 2`), spin/zatrzymanie (`min_speed > 20`), teleport do pitu (`max_time < 130000` ms).
- Usunięcie jednoklatkowego błędu timera na linii start-meta oraz korekta numeracji biegów (`gear - 1`).
- **Normalizacja przestrzenna:** zamiana osi czasu na oś pozycji — podział `normalizedCarPosition` na **1000 segmentów** (`track_segment` `0..999`, ok. `5.8 m` na segment) przez `pd.cut` i uśrednienie telemetrii (w tym `accG_x` oraz `accG_z`).

---

## Etap 4: analiza i wykresy ✅ (UKOŃCZONE — do uzupełnienia wnioski w Markdownie)

- **Plik:** `src/data/processed/analisys.ipynb`.
- **Wyznaczone strefy zakrętów Monzy (`track_segment`):**
  - `Rettifilo`: `(130, 185)`, `Roggia`: `(325, 385)`, `Lesmo`: `(405, 530)`, `Ascari`: `(650, 740)`, `Parabolica`: `(860, 970)`.
- **Wykonane wykresy (5 sztuk):**
  1. Profil prędkości `speedKmh` w funkcji `track_segment` z granicami zakrętów.
  2. Porównanie prędkości najszybszego (`113.577 s`) i najwolniejszego czystego okrążenia (`120.618 s`).
  3. Mapa toru Monza (`carCoordinates_z` vs `carCoordinates_x`, `plt.axis("equal")`) pokolorowana przedziałami prędkości.
  4. **Wykres delty czasu** (`iCurrentTime` wolnego minus szybkiego okrążenia w sekundach — łącznie `+7.04 s`).
  5. Histogram rozkładu czasów czystych okrążeń z podziałem na sesje (`cleanLaps`).
- **Do dopisania (w Etapie 6):** krótkie wnioski tekstowe (komórki Markdown) pod każdym wykresem.

---

## Etap 5: modele ML i „Wirtualny Inżynier” ✅ (UKOŃCZONE)

- **Pliki:** `src/ml/ml.ipynb` oraz `src/ml/enginner.ipynb`.
- **Feature engineering:** tabela `X` (`32 × 25`) — dla każdego z 5 zakrętów: `min_speed`, `exit_speed`, `mean_speed`, `mean_gas`, `mean_brake`; cel `y = cleanLaps`.
- **Porównane modele (`train_test_split` 80/20 + 5-fold `cross_val_score`, pipeline ze `StandardScaler` bez *data leakage*):**
  - `LinearRegression`, `RandomForestRegressor`, `GradientBoostingRegressor` (wykazanie przeuczenia na małej próbce),
  - `Lasso`, `LassoCV`, `ElasticNetCV` (regularyzacja L1/L2),
  - `PLSRegression` (`GridSearchCV`),
  - **Hybryda 1:** `VotingRegressor(ElasticNetCV + PLSRegression)` — `MAE = 0.950 s`, `R² = 0.785`, `CV_MAE = 0.646 s`,
  - **Hybryda 2 (aktualny rekord CV):** `VotingRegressor(RidgeCV + HuberRegressor)` — `MAE = 0.957 s`, `R² = 0.763`, **`CV_MAE = 0.608 s`**,
  - Porównanie z **`mljar-supervised` (`AutoML`)** w trybach `Explain` i `Compete` (dowód na przeuczanie się złożonych kombajnów AutoML na małym zbiorze danych).
- **Wirtualny Inżynier (`src/ml/enginner.ipynb`):**
  - Symulacja *what-if*: podmiana cech badanego okrążenia (`user_lap`) na wartości z rekordu (`best_lap`) i wyliczenie szacowanego zysku w sekundach.
  - **Mapa ciepła `5 zakrętów × 5 cech`** (`sns.heatmap`) diagnozująca styl jazdy (np. zjawisko *slow in, fast out* na wejściu w szykany).

---

## Etap 5.5: optymalizacja i automatyzacja 🚧 (W TOKU)

**Nowe usprawnienia rozwijające model i jego uniwersalność:**

1. **Automatyczna detekcja zakrętów z telemetrii (`accG_x` + `brake`):**
   - Zbudowanie uśrednionego profilu toru (`df.groupby("track_segment").mean()`).
   - Wyznaczenie maski binarnej zakrętów (`accG_x.abs() > próg` lub `brake > próg`) + sklejenie przerw w szykanach przez `.rolling(...)`.
   - Automatyczne wyznaczenie granic `(start, end)` za pomocą `.diff()` oraz weryfikacja wizualna (`plt.axvspan`) na profilu prędkości — krok w stronę działania na **dowolnym torze** bez ręcznego słownika.
2. **Podział na 5 osobnych modeli sektorowych (`y_sectors`):**
   - Wyliczenie międzyczasów z `df.pivot(index=["session", "completedLaps"], columns="track_segment", values="iCurrentTime") / 1000`.
   - Podział całego okrążenia (`0..999`) na 5 stykających się sektorów (zakręt + prosta za nim), tak by suma czasów sektorów równała się `cleanLaps`.
   - Trenowanie 5 mniejszych modeli (po 1 na sektor) na tym samym podziale `train/test` i porównanie sumy predykcji z dotychczasowym modelem globalnym (`CV_MAE = 0.608 s`).
3. **Dodatkowe cechy fizyczne (do przetestowania w modelach sektorowych):**
   - Odwrotność prędkości (`1 / mean_speed`, `1 / min_speed`) — linearyzacja fizycznego wzoru $t = s / v$.
   - `entry_speed` (prędkość na początku sektora), `coast_ratio` (czas bez gazu i hamulca).
   - Cechy bez znoszenia znaków w szykanach: `steerAngle` (`std`), `accG_x` (`max(abs)`), `accG_z` (`min` — szczyt hamowania).
   - Punkt hamowania (`brake_point`) i punkt pełnego gazu (`throttle_point`).
4. **Analiza błędów i stabilniejsza walidacja:**
   - Sprawdzenie `MAE` osobno dla każdego sektora (znalezienie najsłabszego ogniwa).
   - Porównanie zmian w `RepeatedKFold(n_splits=5, n_repeats=10)` zamiast pojedynczego losowania 7 okrążeń testowych.
   - Zaktualizowanie `%store` / zapis modelu do pliku `.joblib` dla aplikacji Streamlit (w tym przetestowanie `hybrid2` w Wirtualnym Inżynierze).

**Punkt kontrolny:** działający automatyczny detektor zakrętów + tabela porównawcza modelu globalnego vs 5 modeli sektorowych.

---

## Etap 6: aplikacja Streamlit, porządki i prezentacja 📋 (DO ZROBIENIA)

1. **Interaktywny dashboard w Streamlit (lokalnie + ewentualnie Streamlit Community Cloud):**
   - Wydzielenie wczytania danych i predykcji z notebooków (zapis wytrenowanego modelu przez `joblib.dump`).
   - Wybór okrążenia z listy (lub sesji) w panelu bocznym.
   - Widok porównawczy z rekordowym okrążeniem (`4, 12`):
     - metryki czasu okrążenia i delty,
     - wykres porównania prędkości + wykres delty czasu,
     - interaktywna mapa toru Monza,
     - mapa ciepła **Wirtualnego Inżyniera** + 3 konkretne rekomendacje tekstowe dla kierowcy (gdzie najwięcej zyska).
2. **Higiena repozytorium (pod oddanie i GitHub):**
   - Poprawka w `.gitignore` (`AutoML_*` z wielkim `L`, `env`, `*.parquet`, `*.csv`, `AGENTS*`) i usunięcie niepotrzebnych plików/folderów tymczasowych (`AutoML_*`, eksperymenty w `src/test/`).
   - Drobne poprawki estetyczne w notebookach (tytuły osi, literówki, usunięcie zbędnych linii `axvline` z mapy ciepła) + krótkie **wnioski w Markdownie** pod wykresami w `analisys.ipynb`, `ml.ipynb` i `enginner.ipynb`.
   - Aktualizacja `requirements.txt` o używane pakiety (w tym `streamlit`, `joblib`).
3. **Profesjonalny `README.md` (wizytówka na GitHub):**
   - Cel projektu i opis architektury (pamięć współdzielona Windows → `pandas` → ML → Wirtualny Inżynier).
   - Wyeksportowane obrazy kluczowych wykresów (mapa Monzy, delta czasu, tabela modeli, mapa ciepła).
   - Kluczowe wnioski (dlaczego regularyzowane modele liniowe + hybryda pokonały AutoML na małej próbce).
   - Krótka instrukcja uruchomienia loggera i aplikacji Streamlit.
4. **Przygotowanie do obrony i pracy pisemnej:**
   - Próbna obrona (walidacja wiedzy — pytania „podchwytliwe” z całego stosu).
   - Szkielet pracy pisemnej na bazie notebooków i `README.md`.

---

## Pomysły na rozbudowę po zaliczeniu (opcjonalne)

- Wsparcie dla wielu torów i aut w Assetto Corsie (oparte na automatycznej detekcji zakrętów z Etapu 5.5).
- Osobny moduł / tryb w Streamlit z publicznymi danymi F1 przez bibliotekę `FastF1` (porównywanie prawdziwych kierowców F1 bez potrzeby uruchamiania lokalnego loggera).

---

## Źródła do nauki

- `pandas`: oficjalny „10 minutes to pandas”, rozdziały o `groupby`, `pivot`, `rolling`
- `scikit-learn`: tutoriale „Getting Started”, „Cross-validation”, „Pipelines” i dokumentacja `RidgeCV` / `HuberRegressor` / `VotingRegressor`
- `streamlit`: oficjalna dokumentacja („Get started”, `st.selectbox`, `st.columns`, `st.pyplot`)
- AC Shared Memory Reference (`ACdocs.pdf`)
