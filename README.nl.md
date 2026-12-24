# Investeren in AI en financiële toezeggingen

[English](README.md) · [Français](README.fr.md) · **Nederlands** · [Tiếng Việt](README.vi.md)

**Kim Phuc Tran**

Hoe bepalen overheidssubsidies, private medefinanciering, afdwingbare toegang tot herbeoordeling en beperkte institutionele capaciteit welke investeringen plaatsvinden en welke diensten gekwalificeerd blijven?

![Investeringsgrens](docs/assets/preview.jpg)

**Interactieve toepassing** · <https://kimphuctran.github.io/ai-investment-qualification/?lang=nl>

Open `docs/index.html` lokaal. De grafieken en bediening werken zonder server. Kies een opgeslagen rekenvoorbeeld. Het voorbeeld over toezeggingen gebruikt de vermelde analytische formule. De brontabellen zijn als CSV beschikbaar.

- Vergelijk drie profielen voor privaat rendement, vier niveaus van beoordelingscapaciteit en zeven financieringsposities.
- Varieer het deelnameoverschot bij twee projecten. Bekijk de verdeling van subsidies en de gekwalificeerde dienstverlening.
- Vergelijk drie contracten over negen herstelperioden, elk met een eigen totaalbudget.
- Bekijk de genormaliseerde gewichten van de 27 EU-landen, met aandacht voor Frankrijk, Duitsland en België.

## Inhoud van de repository

| Map | Functie |
|---|---|
| `demo_tools/` | Gegevens voor de interface voorbereiden en verifiëren |
| `docs/` | Toepassing, grafieken en downloads |
| `qualification_contracts/` | Replicatiecode, vaste invoer en resultaten |
| `qualification_contracts/contract_study/` | Financieringsgrenzen, portefeuilles en herstel |
| `qualification_contracts/source_data/` | Waarnemingen, gewichten en herkomst |
| `qualification_contracts/incentives/` | Onafhankelijke controle van prikkels |
| `qualification_contracts/qualification/` | Capaciteit, herstel en afhankelijkheid |

## Reproductie

**2.0.0** · [`42f700041305bd524870d06131e3e1e480e416ff`](https://github.com/kimphuctran/ai-investment-qualification/tree/42f700041305bd524870d06131e3e1e480e416ff/qualification_contracts)

Controleer vanuit de hoofdmap de bestanden vóór u de berekeningen herhaalt.

```bash
cd qualification_contracts
sha256sum --check SHA256SUMS.txt
```

Ga terug naar de hoofdmap om de resultaten te reproduceren.

```bash
cd qualification_contracts
python -m pip install -r requirements.txt
python contract_study/run_contract_study.py
python contract_study/portfolio_selection.py
python contract_study/recovery_paths.py
python verify_results.py
```

De [replicatiegids](qualification_contracts/README.md) beschrijft de onafhankelijke controles. Na installatie kunt u offline werken met vaste invoer. De berekeningen op eindige toestandsruimten gebruiken lineaire en gemengd-geheeltallige optimalisatie. Platformafhankelijke rekenresiduen en looptijden worden apart vastgelegd.

## Interpretatie en bronnen

De [Eurostat-gegevens](https://doi.org/10.2908/ISOC_EB_AI) betreffen het aandeel bedrijven met 10 tot 49 werkzame personen dat in 2024 AI gebruikte in de 27 EU-landen. Ze leveren blootstellingsgewichten voor een publieke dienst met even grote cohorten. Kosten, rendement, kwalificatieverlies, slaagkansen en capaciteit zijn modelaannames. Geld en tijd zijn uitgedrukt in modeleenheden. De scenario’s zijn niet gekalibreerd op nationale programma’s. [Herkomst](qualification_contracts/source_data/PROVENANCE.md).

Vermeld [`CITATION.cff`](CITATION.cff) en de gebruikte commit. Voor de gegevens gelden de voorwaarden van de aanbieder. Voor Lato geldt de SIL Open Font License 1.1 in `docs/assets/fonts/`.

Kim Phuc Tran · [0000-0002-6005-1497](https://orcid.org/0000-0002-6005-1497) · kim-phuc.tran@ensait.fr
