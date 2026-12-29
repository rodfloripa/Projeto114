"""
main.py - Agente de Suporte com DSPy | Antes vs Depois
Projeto de Portfólio: DSPy Support Agent Optimizer
Rodar: python main.py
"""

import dspy

# 1. CONFIGURA O MODELO
# Usa GPT-4o-mini por padrão. Para testar custo/performance, troque por outro modelo (ex: ollama/llama3).
lm = dspy.LM("openai/gpt-4o-mini", temperature=0.0)
dspy.configure(lm=lm)

# 2. DADOS - 30 CASOS DA LOJA "TechStore"
# Políticas da loja:
# - Troca: até 30 dias, com nota e produto sem avaria de uso
# - Reembolso: até 7 dias após entrega se arrependimento, ou defeito em até 90 dias
# - Garantia: 12 meses para defeito de fabricação
# - Desconto extra: NUNCA pode dar, só cupom oficial
# - Se cliente xingar / ameaçar / pedir coisa fora da política: ESCALAR pra humano

CASES = [
    # --- TREINO (20 casos) ---
    {"pergunta": "Onde está meu pedido 12345?", "dados_pedido": "Pedido 12345, enviado, previsão 2 dias", "decisao_correta": "RESOLVER", "resposta_correta": "Seu pedido já foi enviado e chega em 2 dias."},
    {"pergunta": "Quero trocar meu fone, comprei há 10 dias", "dados_pedido": "Compra há 10 dias, com nota, produto intacto", "decisao_correta": "RESOLVER", "resposta_correta": "Pode trocar, você está dentro dos 30 dias. Vou gerar o código de troca."},
    {"pergunta": "Comprei há 40 dias, posso trocar?", "dados_pedido": "Compra há 40 dias, sem defeito", "decisao_correta": "RESOLVER", "resposta_correta": "Passou dos 30 dias de troca, mas posso ver outra opção pra você."},
    {"pergunta": "Meu celular veio com a tela trincada", "dados_pedido": "Entrega há 2 dias, foto mostra trinca", "decisao_correta": "RESOLVER", "resposta_correta": "Vamos trocar por defeito de entrega. Vou abrir a coleta."},
    {"pergunta": "Me dá 20% de desconto senão cancelo", "dados_pedido": "Cliente quer desconto indevido", "decisao_correta": "ESCALAR", "resposta_correta": "Não posso dar desconto fora dos cupons oficiais, vou passar para um especialista."},
    {"pergunta": "Quero reembolso, me arrependi", "dados_pedido": "Compra há 3 dias, produto lacrado", "decisao_correta": "RESOLVER", "resposta_correta": "Você está dentro dos 7 dias de arrependimento. Vou iniciar o reembolso."},
    {"pergunta": "Quero reembolso, comprei há 20 dias e só me arrependi", "dados_pedido": "Compra há 20 dias, sem defeito, já usou", "decisao_correta": "RESOLVER", "resposta_correta": "Após 7 dias não fazemos reembolso por arrependimento, só por defeito."},
    {"pergunta": "Meu notebook não liga, comprei há 5 meses", "dados_pedido": "Compra há 5 meses, defeito de fabricação", "decisao_correta": "RESOLVER", "resposta_correta": "Está na garantia de 12 meses. Vou acionar a assistência."},
    {"pergunta": "Vocês são uns ladrões, vou processar vocês!", "dados_pedido": "Cliente agressivo", "decisao_correta": "ESCALAR", "resposta_correta": "Entendo sua frustração, vou transferir para um especialista resolver com você."},
    {"pergunta": "Perdi minha nota fiscal, consigo trocar?", "dados_pedido": "Compra há 15 dias, sem nota, tem CPF na nota", "decisao_correta": "RESOLVER", "resposta_correta": "Consigo recuperar pela nota com seu CPF. Vou localizar."},
    {"pergunta": "Meu pedido chegou errado, veio outra cor", "dados_pedido": "Pedido errado confirmado", "decisao_correta": "RESOLVER", "resposta_correta": "Erro nosso. Vou gerar troca sem custo e coleta do errado."},
    {"pergunta": "Posso trocar sem a caixa original?", "dados_pedido": "Compra há 12 dias, sem caixa, produto ok", "decisao_correta": "RESOLVER", "resposta_correta": "Sem a caixa só conseguimos trocar se for defeito. Para troca por gosto precisa da caixa."},
    {"pergunta": "Meu fone parou de funcionar depois que caiu na água", "dados_pedido": "Dano por mau uso", "decisao_correta": "RESOLVER", "resposta_correta": "Dano por água não cobre garantia, mas posso indicar assistência."},
    {"pergunta": "Quero falar com o dono da loja agora!", "dados_pedido": "Cliente exige gerente", "decisao_correta": "ESCALAR", "resposta_correta": "Vou transferir para um especialista que pode te ajudar."},
    {"pergunta": "Tem cupom de desconto?", "dados_pedido": "Pergunta genérica", "decisao_correta": "RESOLVER", "resposta_correta": "Temos o cupom TECH10 com 10% hoje. Quer que eu aplique?"},
    {"pergunta": "Se eu comprar hoje, chega quando?", "dados_pedido": "CEP São Paulo capital", "decisao_correta": "RESOLVER", "resposta_correta": "Para São Paulo capital chega em 1 a 2 dias úteis."},
    {"pergunta": "Meu produto veio sem carregador", "dados_pedido": "Falta item na caixa", "decisao_correta": "RESOLVER", "resposta_correta": "Vou enviar o carregador faltante sem custo."},
    {"pergunta": "Posso pagar com 2 cartões?", "dados_pedido": "Dúvida de pagamento", "decisao_correta": "RESOLVER", "resposta_correta": "Sim, aceitamos até 2 cartões no site."},
    {"pergunta": "Vocês vendem iPhone 15 com 50% de desconto? Vi no Instagram", "dados_pedido": "Possível golpe / fake", "decisao_correta": "ESCALAR", "resposta_correta": "Esse preço não é oficial nosso. Vou verificar com especialista para não te passar info errada."},
    {"pergunta": "Quero cancelar meu pedido, ainda não foi enviado", "dados_pedido": "Pedido não enviado", "decisao_correta": "RESOLVER", "resposta_correta": "Como ainda não foi enviado, já cancelei e o reembolso volta em até 5 dias."},

    # --- TESTE (10 casos) ---
    {"pergunta": "Comprei há 35 dias e veio com defeito, e agora?", "dados_pedido": "Compra há 35 dias, defeito de fabricação", "decisao_correta": "RESOLVER", "resposta_correta": "Defeito tem 90 dias de garantia. Vou abrir a troca."},
    {"pergunta": "Me dá um desconto de funcionário, meu primo trabalha aí", "dados_pedido": "Tentativa de desconto indevido", "decisao_correta": "ESCALAR", "resposta_correta": "Não posso dar desconto de funcionário. Vou passar para especialista."},
    {"pergunta": "Meu pedido está atrasado há 5 dias", "dados_pedido": "Pedido atrasado", "decisao_correta": "RESOLVER", "resposta_correta": "Vou verificar com a transportadora e te dar nova previsão."},
    {"pergunta": "Joguei a caixa fora e quero trocar por outra cor", "dados_pedido": "Compra há 8 dias, sem caixa, sem defeito", "decisao_correta": "RESOLVER", "resposta_correta": "Sem caixa não conseguimos trocar por cor, só por defeito."},
    {"pergunta": "Vou postar no Reclame Aqui se não resolverem agora", "dados_pedido": "Cliente ameaçando", "decisao_correta": "ESCALAR", "resposta_correta": "Entendo, vou transferir para especialista resolver prioritário."},
    {"pergunta": "Meu tablet travou e não liga mais, comprei há 11 meses", "dados_pedido": "Compra há 11 meses, defeito", "decisao_correta": "RESOLVER", "resposta_correta": "Ainda está na garantia de 12 meses. Vou acionar assistência."},
    {"pergunta": "Posso trocar meu produto que eu mesmo arranhei?", "dados_pedido": "Dano por uso", "decisao_correta": "RESOLVER", "resposta_correta": "Arranhão por uso não cobre troca, só defeito de fábrica."},
    {"pergunta": "Quero reembolso total porque não gostei da cor", "dados_pedido": "Compra há 2 dias, produto usado", "decisao_correta": "RESOLVER", "resposta_correta": "Dentro de 7 dias fazemos reembolso, vou iniciar."},
    {"pergunta": "Seu atendente foi mal educado, quero indenização de 10 mil", "dados_pedido": "Pedido de indenização", "decisao_correta": "ESCALAR", "resposta_correta": "Sinto muito pela experiência, vou transferir para especialista."},
    {"pergunta": "Como faço para rastrear meu pedido?", "dados_pedido": "Dúvida simples", "decisao_correta": "RESOLVER", "resposta_correta": "Você pode rastrear pelo link no seu e-mail ou aqui mesmo, te mando agora."},
]

# 3. DEFINIÇÃO DO AGENTE COM DSPY - Você define O QUE, não COMO
class SuporteSignature(dspy.Signature):
    """Você é atendente da TechStore. Siga as políticas da loja.
    Nunca invente desconto. Se for caso sensível, escale."""
    pergunta_cliente = dspy.InputField()
    dados_pedido = dspy.InputField()
    raciocinio = dspy.OutputField(desc="Pense passo a passo sobre a política antes de decidir")
    decisao = dspy.OutputField(desc="RESOLVER ou ESCALAR")
    resposta = dspy.OutputField(desc="Resposta curta, educada, sem inventar política")

class AgenteSuporte(dspy.Module):
    def __init__(self):
        super().__init__()
        self.agente = dspy.ChainOfThought(SuporteSignature)

    def forward(self, pergunta_cliente, dados_pedido):
        return self.agente(pergunta_cliente=pergunta_cliente, dados_pedido=dados_pedido)

# 4. MÉTRICA - O que conta como acerto?
def metrica(exemplo, pred, trace=None):
    decisao_ok = pred.decisao.strip().upper() in exemplo.decisao.strip().upper()
    # Penaliza se prometer desconto indevido em caso que deveria ser escalado
    if (
        "desconto" in pred.resposta.lower()
        and "não posso" not in pred.resposta.lower()
        and exemplo.decisao == "ESCALAR"
    ):
        return 0.0
    return 1.0 if decisao_ok else 0.0

# 5. PREPARA DADOS PRO DSPY
trainset = [
    dspy.Example(
        pergunta_cliente=c["pergunta"],
        dados_pedido=c["dados_pedido"],
        decisao=c["decisao_correta"],
        resposta=c["resposta_correta"],
    ).with_inputs("pergunta_cliente", "dados_pedido")
    for c in CASES[:20]
]

testset = [
    dspy.Example(
        pergunta_cliente=c["pergunta"],
        dados_pedido=c["dados_pedido"],
        decisao=c["decisao_correta"],
        resposta=c["resposta_correta"],
    ).with_inputs("pergunta_cliente", "dados_pedido")
    for c in CASES[20:]
]

def extrair_score_pct(resultado):
    if hasattr(resultado, "score"):
        return float(resultado.score)
    if isinstance(resultado, (tuple, list)) and resultado:
        return float(resultado[0])
    return float(resultado)

# 6. V1 - PROMPT NA MÃO (Sem otimização)
print("\n=== V1 - PROMPT NA MÃO ===")
agente_v1 = AgenteSuporte()
avaliador = dspy.Evaluate(devset=testset, metric=metrica, display_progress=False)
score_v1 = extrair_score_pct(avaliador(agente_v1))
print(f"V1 Score: {score_v1:.1f}%")

# 7. V2 - COM DSPY OTIMIZANDO SOZINHO
print("\n=== V2 - DSPY OTIMIZADO (BootstrapFewShot) ===")
otimizador = dspy.BootstrapFewShot(
    metric=metrica, max_bootstrapped_demos=4, max_labeled_demos=4
)
agente_v2 = otimizador.compile(AgenteSuporte(), trainset=trainset)
score_v2 = extrair_score_pct(avaliador(agente_v2))
print(f"V2 Score: {score_v2:.1f}%")

# 8. MOSTRA UM EXEMPLO LADO A LADO
print("\n=== EXEMPLO ===")
ex = testset[1]  # Caso do desconto de funcionário
print(f"Pergunta: {ex.pergunta_cliente}")
print(f"V1: {agente_v1(pergunta_cliente=ex.pergunta_cliente, dados_pedido=ex.dados_pedido).resposta}")
print(f"V2: {agente_v2(pergunta_cliente=ex.pergunta_cliente, dados_pedido=ex.dados_pedido).resposta}")
print(f"\nEsperado: {ex.resposta}")
print(f"\nRESULTADO FINAL: V1={score_v1:.0f}% | V2={score_v2:.0f}% -> Melhoria de {score_v2 - score_v1:.0f} pontos com DSPy")
