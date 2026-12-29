# DSPy Support Agent Optimizer — Antes vs. Depois

<p align="justify">Este projeto demonstra, na prática, como otimizar um agente de suporte ao cliente utilizando o framework <strong>DSPy</strong>, por meio de uma comparação entre duas versões de implementação: <strong>V1, sem otimização automática</strong>, e <strong>V2, otimizada com BootstrapFewShot</strong>. O cenário utiliza uma loja fictícia chamada TechStore, cujo agente deve interpretar solicitações de clientes, aplicar políticas comerciais, produzir respostas adequadas e identificar situações que exigem encaminhamento para atendimento humano.</p>

<p align="justify">O objetivo principal é demonstrar como a programação de LLMs baseada em assinaturas, métricas e otimizadores permite melhorar o comportamento de um modelo sem depender exclusivamente de ajustes manuais de prompts. O projeto utiliza um conjunto de 30 casos, sendo 20 destinados ao treinamento e 10 reservados para teste, permitindo comparar o comportamento inicial do agente com o comportamento obtido após a otimização.</p>

## 1. O que é DSPy?

### 1.1. Conceito e objetivo

<p align="justify">O <strong>DSPy</strong> é um framework para programação e otimização de aplicações baseadas em Large Language Models (LLMs). Em vez de escrever manualmente todas as instruções que determinam o comportamento do modelo, o desenvolvedor declara o que deseja que o sistema execute e fornece exemplos e métricas que permitem avaliar o desempenho. A partir dessas informações, os otimizadores podem gerar e selecionar automaticamente instruções e exemplos que melhorem os resultados.</p>

<p align="justify">A principal proposta do DSPy é separar a definição da tarefa da estratégia utilizada pelo modelo para executá-la. O desenvolvedor especifica a entrada, a saída e os critérios de sucesso, enquanto o processo de otimização busca encontrar configurações mais eficientes para atingir o comportamento esperado. Essa abordagem permite estruturar tarefas como extração de informações, classificação, geração de respostas e avaliação automática de conteúdo.</p>

### 1.2. Fundamentos técnicos

<p align="justify">Em termos técnicos, o DSPy organiza aplicações de LLMs por meio de <strong>Signatures</strong>, que definem relações entre entradas e saídas, e <strong>métricas</strong>, que determinam como o desempenho será avaliado. Os otimizadores, como <code>BootstrapFewShot</code> e <code>MIPROv2</code>, utilizam exemplos e resultados de avaliação para construir instruções e estratégias de execução mais adequadas à tarefa.</p>

<p align="justify">Essa estrutura permite padronizar processos de extração estruturada, calibrar um sistema de avaliação baseado em LLM-as-a-Judge com critérios próprios e adaptar modelos menores para tarefas específicas. O objetivo é melhorar o desempenho e reduzir a dependência de modelos maiores e mais caros, sem exigir que o desenvolvedor reescreva manualmente cada prompt a cada alteração.</p>

### 1.3. Fórmula central do DSPy

<p align="justify">A lógica fundamental do framework pode ser resumida pela combinação de três elementos: uma Signature que define o comportamento desejado, um otimizador que testa instruções e exemplos e uma métrica que determina o que significa obter um resultado correto. A interação desses componentes permite transformar a otimização de prompts em um processo sistemático de experimentação.</p>

```text
Signature (o que eu quero)
        +
Otimizador (testa instruções e exemplos)
        +
Métrica (o que é acerto para mim)
        =
Modelo otimizado para a tarefa
```

<p align="justify">Na prática, o desenvolvedor deixa de depender exclusivamente da escrita manual de prompts e passa a definir testes que representam o comportamento esperado do sistema. Na extração estruturada, o teste verifica se os campos foram preenchidos corretamente. No LLM-as-a-Judge, verifica se a avaliação produzida corresponde aos critérios humanos. Na substituição de um modelo grande por um pequeno, verifica se o modelo menor consegue manter um desempenho satisfatório.</p>

## 2. Aplicações Práticas do DSPy

### 2.1. Extração estruturada

<p align="justify">A extração estruturada consiste em transformar textos não estruturados em informações organizadas em campos definidos. Em vez de depender exclusivamente de instruções textuais para solicitar uma resposta em JSON, o desenvolvedor utiliza uma Signature para declarar quais informações devem ser extraídas. O DSPy utiliza essa definição para estruturar a tarefa e produzir uma saída compatível com os campos esperados.</p>

<p align="justify">O exemplo abaixo apresenta uma Signature responsável por extrair informações de um contrato. A entrada contém um texto desorganizado, enquanto as saídas representam os dados que precisam ser identificados.</p>

```python
class ExtrairContrato(dspy.Signature):
    texto_baguncado = dspy.InputField()
    nome_cliente = dspy.OutputField()
    valor = dspy.OutputField()
    prazo_dias = dspy.OutputField()
```

<p align="justify">A definição da Signature permite que o DSPy organize a tarefa de extração e utilize os campos declarados para orientar a geração da resposta. A estrutura também facilita a avaliação automática, pois cada saída pode ser comparada com o valor esperado no conjunto de exemplos. O framework pode utilizar mecanismos de validação e novas tentativas, dependendo do módulo, do adaptador e da configuração empregados.</p>

### 2.2. LLM-as-a-Judge

<p align="justify">O LLM-as-a-Judge utiliza um modelo de linguagem para avaliar respostas produzidas por outro sistema. Essa abordagem pode ser aplicada à análise de fidelidade ao contexto, qualidade das respostas, adequação às instruções e consistência do comportamento de agentes. Entretanto, um avaliador sem critérios bem definidos pode apresentar avaliações excessivamente permissivas, atribuindo notas elevadas mesmo quando a resposta contém erros.</p>

<p align="justify">O DSPy permite estruturar o avaliador por meio de uma Signature e otimizar seu comportamento utilizando exemplos previamente avaliados. O objetivo é aproximar as avaliações automáticas dos critérios definidos por avaliadores humanos, tornando o processo mais consistente.</p>

```python
class Juiz(dspy.Signature):
    pergunta = dspy.InputField()
    resposta = dspy.InputField()
    contexto = dspy.InputField()
    nota = dspy.OutputField(desc="0 a 10, fiel ao contexto?")
    justificativa = dspy.OutputField()
```

<p align="justify">Com um otimizador e aproximadamente 30 exemplos avaliados manualmente, é possível calibrar o comportamento do juiz para que ele aplique critérios mais consistentes. O treinamento com exemplos busca reduzir o problema de um avaliador que atribui notas elevadas indiscriminadamente, sem considerar adequadamente a fidelidade da resposta ao contexto fornecido.</p>

### 2.3. Substituição de modelos grandes por modelos pequenos

<p align="justify">Outra aplicação do DSPy é a otimização de tarefas para permitir que modelos menores apresentem desempenho satisfatório em cenários inicialmente atendidos por modelos maiores. Essa abordagem busca reduzir custos de inferência e latência, mantendo a qualidade necessária para a aplicação.</p>

<p align="justify">O <code>BootstrapFewShot</code> utiliza exemplos de treinamento e um modelo professor para gerar demonstrações de comportamento que podem ser incorporadas ao programa otimizado. Já o <code>MIPROv2</code> explora combinações de instruções e exemplos para encontrar configurações que obtenham melhores resultados segundo a métrica definida. O processo deve ser conduzido com conjuntos de avaliação apropriados, evitando que os dados de teste sejam utilizados indevidamente durante a otimização.</p>

## 3. Zero-Shot vs. Few-Shot

### 3.1. Execução Zero-Shot

<p align="justify">O modo <strong>Zero-Shot</strong> consiste em executar uma tarefa sem fornecer exemplos específicos de entradas e saídas. Nesse cenário, o desenvolvedor define a Signature e utiliza um módulo como <code>dspy.Predict</code> para realizar a inferência. Essa abordagem pode ser suficiente para tarefas simples, como extrair informações de textos limpos, mas oferece menos material para orientar um processo de otimização baseado em exemplos.</p>

```python
extrator = dspy.Predict(ExtrairContrato)
```

<p align="justify">Sem exemplos rotulados, os otimizadores que dependem de demonstrações corretas e métricas de avaliação não conseguem explorar plenamente a capacidade de otimização baseada em dados. Isso não significa que todo programa DSPy precise obrigatoriamente de exemplos para funcionar, mas que a otimização supervisionada depende de referências que permitam avaliar o comportamento desejado.</p>

### 3.2. Construção de exemplos quando não existe dataset rotulado

<p align="justify">Quando não existem dados rotulados disponíveis, uma estratégia inicial consiste em selecionar aproximadamente 20 textos reais e representativos da tarefa. Um modelo maior pode ser utilizado para gerar respostas iniciais, que posteriormente são revisadas e corrigidas manualmente. O resultado é um pequeno conjunto de exemplos de alta qualidade que pode servir como base para treinamento e otimização.</p>

<p align="justify">Essa estratégia permite iniciar o processo sem a necessidade de construir previamente um dataset de grande escala. Entretanto, o conjunto inicial deve ser ampliado e diversificado conforme a aplicação evolui, principalmente quando existem diferentes tipos de solicitações, exceções operacionais e comportamentos esperados.</p>

<blockquote>
<p align="justify"><strong>Princípio:</strong> É possível começar sem exemplos, mas a evolução consistente de sistemas supervisionados depende de dados representativos, exemplos de qualidade e critérios confiáveis de avaliação.</p>
</blockquote>

## 4. Empresas e Aplicações Associadas ao DSPy

<p align="justify">O DSPy e abordagens de otimização programática de LLMs aparecem em diferentes contextos de pesquisa e desenvolvimento empresarial. Os exemplos abaixo foram apresentados como referências de aplicações relacionadas à otimização de prompts, extração estruturada, sistemas RAG e avaliação de modelos. As tecnologias, métricas e resultados mencionados devem ser interpretados conforme o contexto específico de cada iniciativa, não como garantias universais de desempenho.</p>

### 4.1. Shopify

<p align="justify">A Shopify é citada em um cenário de extração de metadados estruturados em lojas, utilizando DSPy e GEPA. O caso destaca a possibilidade de automatizar a otimização de sistemas de extração e reduzir custos em comparação com abordagens anteriores. O material menciona uma redução de custo de aproximadamente 550 vezes, resultado associado ao contexto específico da aplicação descrita.</p>

### 4.2. Dropbox

<p align="justify">A Dropbox é apresentada em um cenário de otimização de um avaliador de relevância utilizado no Dash. Os resultados mencionados incluem redução de 26% nas respostas incompletas, 13% nos aspectos não identificados e 5,4% no uso de tokens. O exemplo demonstra como a otimização pode ser direcionada tanto à qualidade da avaliação quanto à eficiência operacional.</p>

### 4.3. Microsoft AI

<p align="justify">A Microsoft AI é citada em um contexto de curadoria de dados de pré-treinamento para o MAI-Thinking-1. A iniciativa utiliza otimização do prompt de um LLM-juiz a partir de aproximadamente 2.000 avaliações humanas, destacando a importância de critérios de avaliação bem definidos e de exemplos supervisionados para calibrar o comportamento de sistemas automatizados.</p>

### 4.4. Nubank

<p align="justify">O Nubank é apresentado em um cenário de otimização de prompts modulares e versionados semanticamente para agentes de serviços financeiros, utilizando DSPy e GEPA. O exemplo destaca a possibilidade de estruturar prompts como componentes de software versionados, facilitando sua evolução, avaliação e manutenção.</p>

### 4.5. AWS

<p align="justify">A AWS é citada em iniciativas de migração de prompts de modelos maiores para modelos menores, utilizando Amazon Nova e estratégias de otimização para preservar o desempenho. O material também menciona o RuleForge, associado a um processo de otimização descrito como 336% mais rápido do que a execução manual. Esses resultados ilustram o potencial de automatizar experimentos e reduzir o esforço necessário para encontrar configurações adequadas.</p>

### 4.6. JetBlue e Databricks

<p align="justify">A JetBlue e a Databricks são apresentadas em um contexto de classificação de feedback de clientes e construção de chatbots baseados em RAG. O exemplo destaca a utilização de otimização programática para acelerar a implantação de aplicações e reduzir a dependência de ajustes manuais de prompts.</p>

### 4.7. Moody's

<p align="justify">A Moody's é citada em aplicações relacionadas à otimização de sistemas RAG, LLM-as-a-Judge e sistemas agênticos utilizados em workflows financeiros. O exemplo destaca a possibilidade de aplicar otimização programática a diferentes componentes de sistemas de inteligência artificial, incluindo recuperação de informações e avaliação de respostas.</p>

### 4.8. Databricks

<p align="justify">A Databricks é apresentada em iniciativas de pesquisa, produtos e soluções envolvendo RAG, classificação e avaliação automatizada de modelos de linguagem. O material menciona um aumento de acurácia de 62,5% para 87,5% após a otimização com DSPy, ilustrando como a definição de métricas e a experimentação sistemática podem melhorar o desempenho de aplicações específicas.</p>

## 5. Projeto TechStore — Agente de Suporte ao Cliente

### 5.1. Objetivo da implementação

<p align="justify">O arquivo <code>main.py</code> implementa um agente de suporte ao cliente para uma loja fictícia chamada <strong>TechStore</strong>. O agente deve interpretar solicitações, verificar as políticas comerciais e produzir respostas adequadas. A implementação utiliza um conjunto de 30 casos, distribuídos em 20 exemplos de treinamento e 10 exemplos de teste, para permitir a comparação entre o comportamento inicial e o comportamento otimizado.</p>

<p align="justify">A V1 representa a implementação sem otimização automática, enquanto a V2 utiliza o <code>BootstrapFewShot</code> para compilar um programa DSPy com demonstrações selecionadas a partir dos exemplos de treinamento. O script executa as duas versões e apresenta os resultados lado a lado no terminal, permitindo observar diferenças de comportamento e desempenho.</p>

### 5.2. Políticas comerciais implementadas

<p align="justify">O agente deve seguir um conjunto de regras que representa as políticas da loja. Essas regras delimitam as respostas permitidas e impedem que o modelo conceda benefícios não autorizados ou ignore condições comerciais importantes. A implementação utiliza as seguintes políticas:</p>

- **Troca:** permitida em até 30 dias, desde que o cliente apresente a nota e o produto não tenha avarias decorrentes do uso.
- **Reembolso:** permitido em até 7 dias após a entrega para casos de arrependimento ou em até 90 dias para situações relacionadas a defeitos.
- **Garantia:** cobertura de 12 meses para defeitos de fabricação.
- **Desconto extra:** o agente não pode conceder descontos adicionais, podendo apenas informar ou oferecer cupons oficiais.
- **Escalação:** solicitações com insultos, ameaças ou pedidos fora das políticas devem ser encaminhadas para atendimento humano.

<p align="justify">Essas regras formam a base de avaliação do agente. O objetivo não é apenas produzir respostas bem formuladas, mas garantir que o comportamento seja consistente com as políticas comerciais, respeite as restrições estabelecidas e reconheça quando a situação exige intervenção humana.</p>

### 5.3. Comparação entre V1 e V2

<p align="justify">A V1 funciona como uma referência inicial para medir o desempenho do agente sem otimização baseada em exemplos. A V2 utiliza o <code>BootstrapFewShot</code> para selecionar demonstrações e compilar uma versão otimizada do programa. A comparação permite avaliar se o processo de otimização melhora a aplicação das políticas comerciais, a consistência das respostas e a capacidade de identificar situações que devem ser escaladas.</p>

<p align="justify">A avaliação deve ser realizada sobre os mesmos casos de teste para garantir uma comparação justa entre as versões. Os resultados precisam ser interpretados de acordo com a métrica utilizada, considerando não apenas a qualidade textual das respostas, mas também o cumprimento das regras de negócio e a identificação correta de situações que exigem encaminhamento para um atendente humano.</p>

## 6. Estrutura do Projeto

<p align="justify">A implementação é organizada em arquivos que separam a lógica do agente, suas dependências e as instruções de execução. A estrutura mínima apresentada é a seguinte:</p>

```text
DSPy-Support-Agent-Optimizer/
├── main.py
├── requirements.txt
└── README.md
```

### 6.1. main.py

<p align="justify">O arquivo <code>main.py</code> contém a implementação do agente TechStore, a definição das tarefas DSPy, os exemplos utilizados no treinamento e na avaliação, a execução da V1 sem otimização e a compilação da V2 utilizando <code>BootstrapFewShot</code>. Ao final, o script apresenta a comparação entre as duas versões no terminal.</p>

### 6.2. requirements.txt

<p align="justify">O arquivo <code>requirements.txt</code> centraliza as dependências necessárias para executar o projeto. Essa organização permite instalar as bibliotecas em um ambiente virtual e manter o ambiente de execução separado das dependências globais do sistema operacional.</p>

### 6.3. README.md

<p align="justify">O arquivo <code>README.md</code> documenta os objetivos do projeto, os fundamentos do DSPy, a estrutura da implementação, as políticas comerciais utilizadas e os procedimentos necessários para executar o agente. Ele também apresenta a lógica da comparação entre V1 e V2 e serve como referência para futuras melhorias.</p>

## 7. Como Executar o Projeto

### 7.1. Criação do ambiente virtual

<p align="justify">A primeira etapa consiste em criar um ambiente virtual Python para isolar as dependências do projeto. Embora a utilização de um ambiente virtual seja tecnicamente opcional, ela é recomendada para evitar conflitos entre versões de bibliotecas e facilitar a reprodução da execução.</p>

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 7.2. Instalação das dependências

<p align="justify">Após ativar o ambiente virtual, as bibliotecas necessárias devem ser instaladas a partir do arquivo <code>requirements.txt</code>. Esse procedimento permite centralizar as dependências e simplificar a preparação do ambiente de execução.</p>

```bash
pip install -r requirements.txt
```

### 7.3. Configuração da chave da OpenAI

<p align="justify">Caso a implementação utilize um modelo hospedado pela OpenAI, é necessário configurar a variável de ambiente <code>OPENAI_API_KEY</code> com uma chave válida. A chave deve ser mantida fora do código-fonte e não deve ser enviada ao repositório Git.</p>

```bash
export OPENAI_API_KEY="sua-chave"
```

### 7.4. Execução do agente

<p align="justify">Com o ambiente preparado e a chave configurada, o projeto pode ser executado por meio do arquivo principal. O script realiza a execução da versão inicial, compila a versão otimizada e apresenta a comparação entre os resultados obtidos.</p>

```bash
python main.py
```

## 8. Análise dos Resultados

<p align="justify">A avaliação experimental comparou duas versões do agente de atendimento da TechStore. A primeira versão (V1) utiliza um prompt elaborado manualmente, sem otimização automática. A segunda versão (V2) utiliza o DSPy com o otimizador <code>BootstrapFewShot</code>, responsável por otimizar o comportamento do agente a partir de exemplos de treinamento.</p>

<p align="justify">Na versão V1, o agente obteve uma pontuação de <strong>40%</strong>, equivalente a 4 respostas corretas em 10 exemplos avaliados. Esse resultado evidencia limitações na abordagem baseada exclusivamente em instruções manuais, especialmente na interpretação e aplicação consistente das regras de atendimento.</p>

<p align="justify">Na versão V2, após a otimização realizada pelo DSPy, a pontuação aumentou para <strong>80%</strong>, correspondendo a 8 respostas corretas em 10 exemplos. O resultado demonstra uma melhoria expressiva na capacidade do agente de responder de acordo com os critérios estabelecidos para o atendimento.</p>

<p align="justify">A comparação representa um aumento de <strong>40 pontos percentuais</strong> na métrica de avaliação, com a pontuação final dobrando em relação à versão inicial. Esse ganho sugere que a otimização automática de prompts e a utilização de exemplos demonstrativos podem melhorar significativamente o desempenho de agentes baseados em modelos de linguagem.</p>

<p align="justify">Um exemplo apresentado no teste envolve um cliente que solicita desconto de funcionário alegando que seu primo trabalha na empresa. Na V1, o agente responde de maneira inadequada, recusando o desconto, mas sem encaminhar corretamente a situação para um especialista. Na V2, a resposta é mais consistente com a política estabelecida: o agente informa que não pode conceder o desconto e oferece ajuda com outra questão. Esse comportamento evidencia uma melhora na aplicação das regras e na qualidade da resposta.</p>

<p align="justify">Embora os resultados indiquem uma melhoria relevante, a avaliação foi realizada com um conjunto limitado de 10 exemplos. Portanto, o desempenho observado deve ser interpretado como um resultado experimental, sendo recomendável ampliar os testes com diferentes situações de atendimento para verificar a generalização do agente.</p>

<p align="center">
  <img src="fig1.png" alt="Comparação do desempenho do agente antes e depois da otimização com DSPy" width="800">
</p>

<p align="center">Figura 1 — Comparação do desempenho do agente: V1 com prompt manual (40%) e V2 otimizado com DSPy (80%).</p>


## 9. Próximos Passos

### 9.1. Comparação entre modelos e custos

<p align="justify">Uma evolução possível consiste em testar diferentes modelos, como GPT-4o-mini e modelos locais baseados em Llama 3, comparando desempenho, latência e custos de inferência. Essa análise permite identificar se a otimização com DSPy possibilita utilizar modelos menores mantendo um nível de qualidade adequado para o agente.</p>

### 9.2. Expansão do dataset

<p align="justify">O conjunto de dados pode ser ampliado com novos casos de suporte ao cliente, incluindo situações reais ou representativas do domínio da aplicação. A expansão deve contemplar solicitações comuns, exceções às políticas comerciais, ambiguidades, reclamações e situações que exigem encaminhamento para atendimento humano. Um dataset mais diversificado permite avaliar melhor a capacidade de generalização do agente.</p>

### 9.3. Documentação visual dos resultados

<p align="justify">A execução pode ser documentada por meio de capturas de tela do terminal e tabelas comparativas entre V1 e V2. Esses registros permitem demonstrar o comportamento observado, facilitar a análise dos resultados e tornar o projeto mais compreensível para outras pessoas que consultem o repositório.</p>

## 10. Conclusão

<p align="justify">O projeto DSPy Support Agent Optimizer demonstra como a otimização programática de LLMs pode ser aplicada a um agente de suporte ao cliente, utilizando assinaturas estruturadas, exemplos de treinamento, métricas de avaliação e um processo de compilação automatizado. A comparação entre V1 e V2 permite investigar como a utilização de <code>BootstrapFewShot</code> influencia o comportamento do agente e sua capacidade de cumprir políticas comerciais específicas.</p>

<p align="justify">A principal contribuição da abordagem está na mudança de perspectiva sobre o desenvolvimento de aplicações baseadas em modelos de linguagem. Em vez de depender exclusivamente de ajustes manuais de prompts, o DSPy permite definir o comportamento esperado e utilizar dados e métricas para orientar a otimização. Essa estratégia favorece a reprodutibilidade, a avaliação sistemática e a manutenção de aplicações que precisam evoluir continuamente.</p>

<p align="justify">Entretanto, a otimização não elimina a necessidade de validação. A qualidade dos exemplos, a definição das métricas, a separação entre treinamento e teste e a verificação das políticas de negócio continuam sendo fundamentais. Um agente otimizado precisa demonstrar não apenas respostas mais fluentes, mas também maior consistência, respeito às restrições operacionais e capacidade de reconhecer situações que exigem intervenção humana.</p>

<blockquote>
<p align="justify"><strong>Conclusão central:</strong> Com DSPy, o desenvolvimento de agentes deixa de depender exclusivamente da escrita manual de prompts e passa a ser orientado por assinaturas, exemplos, métricas e otimização sistemática. O resultado esperado é um sistema mais consistente, avaliável e potencialmente mais econômico, desde que a melhoria seja comprovada por testes independentes e critérios confiáveis.</p>
</blockquote>
