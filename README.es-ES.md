

# Razonamiento Generalizable mediante Minimización de Energía Composicional

<table style="width: 100%;" border="0" style="border: 0px">
    <tr>
        <td style="vertical-align: top; padding-right: 20px; width: 50%" width="50%" border="0">
            <div align="left">
                <img src="assets/comp_reasoning.gif" width="100%">
            </div>
        </td>
        <td style="vertical-align: top; width: 50%" width="50%" border="0">
            <h3><a href="https://.github.io/"Razonamiento Generalizable mediante Minimización de Energía Composicional</a></h3>
            <p>
                <a href="https://alexoarga.github.io/">Alexandru Oarga</a>*, y
                <a href="https://yilundu.github.io/">Yilun Du</a>*,
                <br />
                En Neural Information Processing Systems (NeurIPS), 2025
                <br />
                <a href="https://arxiv.org/abs/2510.20607">[Artículo]</a>
                <a href="https://alexoarga.github.io/compositional_reasoning/">[Página del Proyecto]</a>
            </p>
        </td>
    </tr>
</table>


## 1. Requisitos
```
hydra-core
torch
torch-geometric
torch-scatter
torch-sparse
```

## 2. Conjunto de Datos

- Los datos y los scripts de generación están disponibles en la carpeta `comp_reasoning/data/`.
- Los datos de 3SAT se pueden descargar [aquí](https://drive.google.com/file/d/1FGPS0Ox4lOp5UCaFRqwfVTy2SvtqOAuQ/view?usp=sharing)
- Los embeddings precalculados para crucigramas se pueden descargar [aquí](https://drive.google.com/file/d/1_YteXjmiRs4T4GhBJgHCZaL7y279IRvI/view?usp=sharing)

## 3. Entrenamiento

- Entrenar N-damas
    ```bash
    ./scripts/train_nqueens.sh
    ```
- Entrenar 3-SAT
    ```bash
    ./scripts/train_3sat.sh
    ```
- Entrenar Coloreado de Grafos
    ```bash
    ./scripts/train_color.sh
    ```
- Entrenar Crucigramas
    ```bash
    ./scripts/train_color.sh
    ```

## 4. Evaluación

- Evaluar N-damas
    ```bash
    ./scripts/eval_nqueens.sh
    ```
- Evaluar 3-SAT
    ```bash
    ./scripts/eval_3sat_20.sh
    ./scripts/eval_3sat_50.sh
    ```
- Evaluar Coloreado de Grafos
    ```bash
    ./scripts/eval_color.sh
    ```
    Para evaluar en múltiples archivos de grafos, ejecuta:
    ```bash
    ./scripts/eval_colors_dir.sh
    ```
- Evaluar Crucigramas
    ```bash
    ./scripts/eval_crosswords.sh
    ```

## Bibtex

```
@InProceedings{oarga2025generalizable,
    author    = {Oarga, Alexandru and Du, Yilun},
    title     = {Generalizable Reasoning through Compositional Energy Minimization},
    booktitle = {Advances in Neural Information Processing Systems},
    year      = {2025}
}
```
