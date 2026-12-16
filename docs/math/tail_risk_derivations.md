# Tail risk: derivation of Lemma A1

> Companion to `tail_risk.md` §A1. Implemented in `src/project/risk/es_backtest.py` (`es_normal`, `es_t`); checked against numerical integration in V1.

**Lemma A1.** Let $X$ have a continuous distribution with $\mathbb E|X|<\infty$ and quantile function $F^{-1}$, and let $\mathrm{VaR}_u=-F^{-1}(u)$. Then $\mathrm{ES}_\alpha=-\mathbb E[X\mid X\le F^{-1}(\alpha)]=\frac1\alpha\int_0^\alpha\mathrm{VaR}_u\,du$.

*Proof.* Write $X=F^{-1}(U)$ in law, with $U$ uniform on $(0,1)$. By continuity of $F$, $P(X\le F^{-1}(\alpha))=\alpha$, and the events $\{X\le F^{-1}(\alpha)\}$ and $\{U\le\alpha\}$ agree up to a null set. So $\mathbb E[X\mathbf 1\{X\le F^{-1}(\alpha)\}]=\int_0^\alpha F^{-1}(u)\,du$. Divide by $-\alpha$. ∎

Both forecast distributions are symmetric about 0, so for a standardized $Z$ with density $f$ and $q=F_Z^{-1}(1-\alpha)>0$, $\mathrm{ES}=\frac{\sqrt{h}}\alpha\int_q^\infty x f(x)\,dx$.

**Normal.** $\varphi'(x)=-x\varphi(x)$, so $\int_q^\infty x\varphi(x)\,dx=\varphi(q)$ and $\mathrm{ES}=\sqrt h\,\varphi(z_{1-\alpha})/\alpha$.

**Student-t.** Let $g_\nu$ be the $t_\nu$ density, $g_\nu(x)\propto(1+x^2/\nu)^{-(\nu+1)/2}$. Then $g_\nu'(x)=-\frac{(\nu+1)x}{\nu+x^2}g_\nu(x)$, hence

$$\frac{d}{dx}\big[(\nu+x^2)g_\nu(x)\big]=2x\,g_\nu(x)-(\nu+1)x\,g_\nu(x)=-(\nu-1)\,x\,g_\nu(x).$$

For $\nu>1$, $(\nu+x^2)g_\nu(x)=O(x^{1-\nu})\to0$, so $\int_q^\infty x g_\nu(x)\,dx=\frac{\nu+q^2}{\nu-1}g_\nu(q)$. A $t_\nu$ variable has variance $\nu/(\nu-2)$ for $\nu>2$; scaling it by $\sqrt{(\nu-2)/\nu}$ gives unit variance and multiplies the ES by the same factor:

$$\mathrm{ES}=\sqrt{\tfrac{\nu-2}{\nu}}\;\frac{g_\nu(q)}{\alpha}\,\frac{\nu+q^2}{\nu-1}\,\sqrt h,\qquad q=t_\nu^{-1}(1-\alpha).$$

**Units.** $g_\nu$, $\varphi$, $q$ and $\alpha$ are dimensionless, so ES has the units of $\sqrt h$ (a monthly return). ∎
