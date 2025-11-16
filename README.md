# Sistema de Inspeção Visual Automatizada

Interface gráfica para inspeção visual de peças, com detecção automática e contagem de aprovados/reprovados. Desenvolvido para ambientes industriais, com tema escuro e indicadores claros de status.


## Funcionalidades

- Interface profissional (PyQt6) com tema escuro para uso em fábrica
- Detecção automática de conformidade
- Contadores de peças aprovadas e reprovadas
- Ajuste de sensibilidade em tempo real
- Indicadores visuais: verde (aprovado), vermelho (reprovado)



## Instalação

1. Clone o repositório:

   ```sh
   git clone https://github.com/seu-usuario/seu-repositorio.git
   cd seu-repositorio
   ```

2. Crie e ative um ambiente virtual (recomendado):

   ```sh
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/Mac:
   source .venv/bin/activate
   ```

3. Instale as dependências:

   ```sh
   pip install -r requirements.txt
   ```



## Uso

Execute a interface principal:

```sh
python sistema_inspecao_otimizado.py
```



### Exemplo de uso

- Ajuste a sensibilidade pelo slider para calibrar a detecção.
- O sistema exibirá imagens e atualizará os contadores automaticamente.
- Peças aprovadas aparecem com destaque verde, reprovadas em vermelho.



## Estrutura do Projeto

- `sistema_inspecao_otimizado.py`: Interface principal (PyQt6)
- `sistema_inspecao_ctk.py`: Protótipo em customtkinter (opcional)
- `config_manager.py`, `buffer_pool.py`, etc.: Módulos auxiliares
- `imagens/`, `Imagens Shape Aprovadas/`, `Imagens_Teste/`: Pastas de imagens



## Requisitos

- Python 3.10+
- PyQt6
- Pillow



## Licença

[MIT](LICENSE)



## Créditos

Desenvolvido por [Manoel Miranda].
