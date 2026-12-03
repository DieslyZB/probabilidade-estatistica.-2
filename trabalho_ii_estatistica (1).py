"""Funções de inferência estatística. Desvios são informados na unidade original."""
import math
from scipy import stats


def _nivel(p):
    if not 0 < p < 1:
        raise ValueError('O nível deve estar entre 0 e 1.')


def _positivo(x, nome):
    if not math.isfinite(x) or x <= 0:
        raise ValueError(f'{nome} deve ser positivo e finito.')


def _n(n, minimo=2):
    if isinstance(n, bool) or not isinstance(n, int) or n < minimo:
        raise ValueError(f'n deve ser inteiro >= {minimo}.')


def _prop(x, n):
    _n(n, 1)
    if isinstance(x, bool) or not isinstance(x, int) or not 0 <= x <= n:
        raise ValueError('sucessos deve ser inteiro entre 0 e n.')
    return x / n


def _fpc(n, populacao):
    if populacao is None:
        return 1.0
    _n(populacao, 2)
    if populacao < n:
        raise ValueError('A população não pode ser menor que a amostra.')
    return math.sqrt((populacao - n) / (populacao - 1))


def _ic(estimativa, inferior, superior, distribuicao, **extra):
    return dict(estimativa=estimativa, margem_erro=(superior-inferior)/2,
                inferior=inferior, superior=superior, distribuicao=distribuicao,
                **extra)


def _teste(valor, dist, alternativa, alfa, parametro, padrao):
    _nivel(alfa)
    if alternativa not in ('bilateral', 'esquerda', 'direita'):
        raise ValueError('Alternativa: bilateral, esquerda ou direita.')
    if alternativa == 'bilateral':
        p = min(1., 2 * min(dist.cdf(valor), dist.sf(valor)))
        criticos = (float(dist.ppf(alfa/2)), float(dist.ppf(1-alfa/2)))
        sinal = '!='
    elif alternativa == 'esquerda':
        p, criticos, sinal = dist.cdf(valor), (float(dist.ppf(alfa)),), '<'
    else:
        p, criticos, sinal = dist.sf(valor), (float(dist.ppf(1-alfa)),), '>'
    rejeita = bool(p <= alfa)
    return dict(H0=f'{parametro} = {padrao}', H1=f'{parametro} {sinal} {padrao}',
                estatistica=float(valor), p_valor=float(p), valores_criticos=criticos,
                alfa=alfa, rejeita_H0=rejeita,
                conclusao='Rejeitar H0.' if rejeita else 'Não rejeitar H0.')


def ic_media(media, n, desvio, conhecida=False, confianca=.95):
    """Z com sigma conhecido; t com desvio amostral e sigma desconhecido."""
    _n(n); _positivo(desvio, 'desvio'); _nivel(confianca)
    dist = stats.norm if conhecida else stats.t(n-1)
    margem = dist.ppf((1+confianca)/2) * desvio/math.sqrt(n)
    return _ic(media, media-margem, media+margem, 'Z' if conhecida else 't')


def ic_proporcao(sucessos, n, confianca=.95, populacao=None):
    """Intervalo normal (Wald); exige >=5 sucessos e >=5 fracassos."""
    p = _prop(sucessos, n); _nivel(confianca)
    if min(sucessos, n-sucessos) < 5:
        raise ValueError('A aproximação normal exige >=5 sucessos e fracassos.')
    margem = stats.norm.ppf((1+confianca)/2)*math.sqrt(p*(1-p)/n)*_fpc(n, populacao)
    return _ic(p, p-margem, p+margem, 'Z',
               observacao='Wald: limites podem ultrapassar [0,1]; não foram truncados.')


def ic_variancia(variancia, n, confianca=.95):
    """População normal. O intervalo qui-quadrado é assimétrico."""
    _n(n); _positivo(variancia, 'variancia'); _nivel(confianca)
    a = 1-confianca
    lo = (n-1)*variancia/stats.chi2.ppf(1-a/2,n-1)
    hi = (n-1)*variancia/stats.chi2.ppf(a/2,n-1)
    return _ic(variancia, lo, hi, 'qui-quadrado',
               margem_inferior=variancia-lo, margem_superior=hi-variancia,
               observacao='margem_erro é a semiamplitude; veja margens assimétricas.')


def teste_media(media, n, desvio, mu0, conhecida=False, alternativa='bilateral', alfa=.05):
    _n(n); _positivo(desvio, 'desvio')
    dist = stats.norm if conhecida else stats.t(n-1)
    r = _teste((media-mu0)/(desvio/math.sqrt(n)),dist,alternativa,alfa,'mu',mu0)
    return dict(r, distribuicao='Z' if conhecida else 't')


def teste_duas_medias(media1, n1, desvio1, media2, n2, desvio2,
                      conhecidas=False, iguais=False, diferenca0=0,
                      alternativa='bilateral', alfa=.05):
    """Amostras independentes: Z, t combinada ou t de Welch (padrão)."""
    _n(n1); _n(n2); _positivo(desvio1,'desvio1'); _positivo(desvio2,'desvio2')
    a, b = desvio1**2/n1, desvio2**2/n2
    if conhecidas:
        erro, dist, nome, gl = math.sqrt(a+b), stats.norm, 'Z', None
    elif iguais:
        gl = n1+n2-2
        sp2 = ((n1-1)*desvio1**2+(n2-1)*desvio2**2)/gl
        erro, dist, nome = math.sqrt(sp2*(1/n1+1/n2)), stats.t(gl), 't combinada'
    else:
        gl = (a+b)**2/(a*a/(n1-1)+b*b/(n2-1))
        erro, dist, nome = math.sqrt(a+b), stats.t(gl), 't de Welch'
    return dict(_teste((media1-media2-diferenca0)/erro,dist,alternativa,alfa,
                       'mu1 - mu2',diferenca0), distribuicao=nome, graus_liberdade=gl)


def teste_proporcao(sucessos, n, p0, alternativa='bilateral', alfa=.05, populacao=None):
    p = _prop(sucessos,n); _nivel(p0)
    if min(n*p0,n*(1-p0)) < 5:
        raise ValueError('Sob H0 são necessários >=5 sucessos e fracassos esperados.')
    erro = math.sqrt(p0*(1-p0)/n)*_fpc(n,populacao)
    _positivo(erro,'erro padrão (não se aplica a censo completo)')
    return dict(_teste((p-p0)/erro,stats.norm,alternativa,alfa,'p',p0),distribuicao='Z')


def teste_duas_proporcoes(sucessos1, n1, sucessos2, n2, alternativa='bilateral', alfa=.05):
    p1,p2 = _prop(sucessos1,n1),_prop(sucessos2,n2)
    p = (sucessos1+sucessos2)/(n1+n2)
    if min(n1*p,n1*(1-p),n2*p,n2*(1-p)) < 5:
        raise ValueError('Contagens esperadas insuficientes para aproximação normal.')
    erro = math.sqrt(p*(1-p)*(1/n1+1/n2))
    return dict(_teste((p1-p2)/erro,stats.norm,alternativa,alfa,'p1 - p2',0),distribuicao='Z')


def teste_variancia(variancia, n, variancia0, alternativa='bilateral', alfa=.05):
    _n(n); _positivo(variancia,'variancia'); _positivo(variancia0,'variancia0')
    return dict(_teste((n-1)*variancia/variancia0,stats.chi2(n-1),alternativa,alfa,
                       'sigma²',variancia0),distribuicao='qui-quadrado')


def teste_duas_variancias(variancia1,n1,variancia2,n2,alternativa='bilateral',alfa=.05):
    _n(n1); _n(n2); _positivo(variancia1,'variancia1'); _positivo(variancia2,'variancia2')
    return dict(_teste(variancia1/variancia2,stats.f(n1-1,n2-1),alternativa,alfa,
                       'sigma1² / sigma2²',1),distribuicao='F')


def erro_tipo_ii(mu0, mu_real, sigma, n, alfa=.05, alternativa='bilateral'):
    """Beta do teste Z de uma média, sigma conhecido, sob mu_real."""
    _n(n,1); _positivo(sigma,'sigma'); _nivel(alfa)
    erro = sigma/math.sqrt(n)
    if alternativa == 'bilateral':
        z = stats.norm.ppf(1-alfa/2)
        lo,hi = mu0-z*erro,mu0+z*erro
    elif alternativa == 'direita':
        lo,hi = -math.inf,mu0+stats.norm.ppf(1-alfa)*erro
    elif alternativa == 'esquerda':
        lo,hi = mu0+stats.norm.ppf(alfa)*erro,math.inf
    else:
        raise ValueError('Alternativa inválida.')
    beta = stats.norm.cdf((hi-mu_real)/erro)-stats.norm.cdf((lo-mu_real)/erro)
    return dict(beta=float(beta),poder=float(1-beta),regiao_nao_rejeicao=(lo,hi))


def tamanho_amostra(mu0, mu_real, sigma, alfa=.05, beta=.20, alternativa='bilateral'):
    """Menor n inteiro com beta calculado <= beta alvo, para teste Z."""
    _nivel(alfa); _nivel(beta); _positivo(sigma,'sigma')
    if mu_real == mu0:
        raise ValueError('Informe uma diferença relevante diferente de zero.')
    if alternativa == 'direita' and mu_real < mu0 or alternativa == 'esquerda' and mu_real > mu0:
        raise ValueError('O efeito deve estar na direção de H1.')
    def atende(n):
        return erro_tipo_ii(mu0,mu_real,sigma,n,alfa,alternativa)['beta'] <= beta
    superior = 1
    while not atende(superior):
        superior *= 2
        if superior > 2**52:
            raise ValueError('Tamanho necessário excede o limite numérico.')
    inferior = 1
    while inferior < superior:
        meio = (inferior+superior)//2
        if atende(meio): superior = meio
        else: inferior = meio+1
    return dict(n_minimo=inferior,**erro_tipo_ii(mu0,mu_real,sigma,inferior,alfa,alternativa))


def regressao_linear(x, y, confianca=.95, prever=None):
    """Mínimos quadrados: y = intercepto + inclinacao*x; inferência da inclinação."""
    _nivel(confianca)
    x,y = list(x),list(y)
    if len(x)!=len(y) or len(x)<3:
        raise ValueError('Informe pares x,y de mesmo tamanho, com n >=3.')
    if not all(math.isfinite(v) for v in x+y) or len(set(x))<2 or len(set(y))<2:
        raise ValueError('Dados finitos e variação em x e y são necessários.')
    r = stats.linregress(x,y)
    margem = stats.t.ppf((1+confianca)/2,len(x)-2)*r.stderr
    return dict(intercepto=float(r.intercept),inclinacao=float(r.slope),r=float(r.rvalue),
                r_quadrado=float(r.rvalue**2),p_valor_inclinacao=float(r.pvalue),
                ic_inclinacao=(float(r.slope-margem),float(r.slope+margem)),
                previsao=None if prever is None else float(r.intercept+r.slope*prever))
