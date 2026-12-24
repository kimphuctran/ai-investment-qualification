# Investissement en IA et engagement financier

[English](README.md) · **Français** · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

**Kim Phuc Tran**

Comment les subventions publiques, le cofinancement privé, le droit de réexamen et les capacités limitées des institutions déterminent-ils les investissements et les services qui restent qualifiés ?

![Frontière d’investissement](docs/assets/preview.jpg)

**Explorateur interactif** · <https://kimphuctran.github.io/ai-investment-qualification/?lang=fr>

Ouvrez `docs/index.html` en local. Les graphiques et commandes fonctionnent sans serveur. Les sélecteurs affichent les cas enregistrés. L’exemple d’engagement applique la formule analytique indiquée. Téléchargez les tables sources au format CSV.

- Comparez trois profils de rendement privé, quatre capacités de réexamen et sept niveaux de financement.
- Faites varier le surplus de participation dans un exemple exact à deux projets. Observez la répartition des subventions et les services qualifiés.
- Comparez trois contrats sur neuf périodes de reprise, chacun avec son propre budget total.
- Étudiez les poids normalisés des 27 pays de l’UE, en particulier la France, l’Allemagne et la Belgique.

## Contenu du dépôt

| Dossier | Fonction |
|---|---|
| `demo_tools/` | Préparation et vérification des données de l’interface |
| `docs/` | Application, graphiques et données à télécharger |
| `qualification_contracts/` | Code de réplication, entrées figées et résultats |
| `qualification_contracts/contract_study/` | Frontières, portefeuilles et reprise |
| `qualification_contracts/source_data/` | Observations, poids et provenance |
| `qualification_contracts/incentives/` | Vérification indépendante des incitations |
| `qualification_contracts/qualification/` | Capacité, reprise et dépendance |

## Réplication

**2.0.0** · [`42f700041305bd524870d06131e3e1e480e416ff`](https://github.com/kimphuctran/ai-investment-qualification/tree/42f700041305bd524870d06131e3e1e480e416ff/qualification_contracts)

À partir de la racine, vérifiez les fichiers avant de recalculer les résultats.

```bash
cd qualification_contracts
sha256sum --check SHA256SUMS.txt
```

Revenez à la racine pour la réplication.

```bash
cd qualification_contracts
python -m pip install -r requirements.txt
python contract_study/run_contract_study.py
python contract_study/portfolio_selection.py
python contract_study/recovery_paths.py
python verify_results.py
```

Le [guide de réplication](qualification_contracts/README.md) détaille les vérifications indépendantes. Les entrées figées permettent de travailler hors ligne après installation. Les calculs sur états finis utilisent la programmation linéaire et la programmation mixte en nombres entiers. Les résidus numériques et temps de calcul liés à la plateforme sont consignés séparément.

## Interprétation et sources

Les [observations Eurostat](https://doi.org/10.2908/ISOC_EB_AI) portent sur la part des entreprises de 10 à 49 personnes utilisant l’IA en 2024 dans l’UE à 27. Elles servent à pondérer l’exposition pour un objectif de service public à cohortes de même taille. Les coûts, rendements, pertes de qualification, probabilités de succès et capacités sont des hypothèses. Les montants et périodes sont en unités du modèle. Ces scénarios ne représentent pas des programmes nationaux étalonnés. [Provenance](qualification_contracts/source_data/PROVENANCE.md).

Citez [`CITATION.cff`](CITATION.cff) et le commit utilisé. Les conditions du fournisseur restent applicables aux données. Police Lato sous SIL Open Font License 1.1 dans `docs/assets/fonts/`.

Kim Phuc Tran · [0000-0002-6005-1497](https://orcid.org/0000-0002-6005-1497) · kim-phuc.tran@ensait.fr
