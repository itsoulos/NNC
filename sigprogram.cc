# include <sigprogram.h>
# include <math.h>


static double sig(const double *X)
{

	return 1.0/(1.0+exp(-X[0]));
}

static double remf(const double *X)
{
	return X[0]-(int)X[0];
}

SigProgram::SigProgram(int d,int outputs,int hiddenBound,int outputBound,int biasBound,int decimals)
	:Cprogram(d)
{
	int r;
	Start.cut(0);

	parser.AddFunction("sig",sig,1);
	parser.AddFunction("remf",remf,1);

	Sig.set("sig",1);
	s0.set("s0",0);
    Outputs.set("OUTPUTS",0); Sep.set(":",1);
    if(outputs>1) { int q=newRule(); for(int k=0;k<outputs;++k) { if(k) rule[q]->addSymbol(&Sep); rule[q]->addSymbol(&Out); } Outputs.addRule(rule[q]); }
	sx.set("sx",0);
	SigFunction.set("SIGF",0);
	Abs.set("remf",1);

	r=newRule();
	rule[r]->addSymbol(&s0);
	Start.addRule(rule[r]);

	r=newRule();
	rule[r]->addSymbol(outputs>1?&Outputs:&Out);
	rule[r]->addSymbol(&Mult);
	rule[r]->addSymbol(&Sig);
	rule[r]->addSymbol(&Lpar);
	rule[r]->addSymbol(&sx);
	rule[r]->addSymbol(&Plus);
	rule[r]->addSymbol(biasBound?&BiasOut:&Out);
	rule[r]->addSymbol(&Rpar);
	s0.addRule(rule[r]);


	r=newRule();
	rule[r]->addSymbol(outputs>1?&Outputs:&Out);
	rule[r]->addSymbol(&Mult);
	rule[r]->addSymbol(&Sig);
	rule[r]->addSymbol(&Lpar);
	rule[r]->addSymbol(&sx);
	rule[r]->addSymbol(&Plus);
	rule[r]->addSymbol(biasBound?&BiasOut:&Out);
	rule[r]->addSymbol(&Rpar);
	rule[r]->addSymbol(&Plus);
	rule[r]->addSymbol(&s0);
	s0.addRule(rule[r]);


	r=newRule();
	rule[r]->addSymbol(hiddenBound?&HiddenOut:&Out);
	rule[r]->addSymbol(&Mult);
	rule[r]->addSymbol(&XXlist);
	sx.addRule(rule[r]);

	r=newRule();
	rule[r]->addSymbol(hiddenBound?&HiddenOut:&Out);
	rule[r]->addSymbol(&Mult);
	rule[r]->addSymbol(&XXlist);
	rule[r]->addSymbol(&Plus);
	rule[r]->addSymbol(&sx);
	sx.addRule(rule[r]);


	/**/
	DigitList.cut(0);
	smallNumber.set("SMALLNUMBER",0);

	r=newRule();
	rule[r]->addSymbol(&Digit0);
	smallNumber.addRule(rule[r]);

	r=newRule();
	rule[r]->addSymbol(&Digit0);
	rule[r]->addSymbol(&Digit0);
	smallNumber.addRule(rule[r]);

	r=newRule();
	rule[r]->addSymbol(&Digit0);
	DigitList.addRule(rule[r]);

	r=newRule();
	rule[r]->addSymbol(&Digit0);
	rule[r]->addSymbol(&DigitList);
	DigitList.addRule(rule[r]);

	Out.set("OUT",0);
	
	r=newRule();
	rule[r]->addSymbol(&Lpar);
	rule[r]->addSymbol(&DigitList);
	rule[r]->addSymbol(&Dot);
	rule[r]->addSymbol(&DigitList);
	rule[r]->addSymbol(&Rpar);
	Out.addRule(rule[r]);

	r=newRule();
	rule[r]->addSymbol(&Lpar);
	rule[r]->addSymbol(&Minus);
	rule[r]->addSymbol(&DigitList);
	rule[r]->addSymbol(&Dot);
	rule[r]->addSymbol(&DigitList);
	rule[r]->addSymbol(&Rpar);
	Out.addRule(rule[r]);

    if(outputBound) {
        boundedNumber(Out,0,outputBound,decimals);
        boundedNumber(HiddenOut,1,hiddenBound,decimals);
        boundedNumber(BiasOut,2,biasBound,decimals);
    }

}

void SigProgram::boundedNumber(Symbol &target,int slot,int bound,int decimals) {
    target.cut(0); target.set("BOUNDED",0);
    Symbol &mag=magnitudes[slot]; mag.set("MAG",0);
    integers[slot].resize(bound+1);
    for(int i=0;i<=bound;++i) {
        integers[slot][i].set(std::to_string(i)+(i==bound?".0":"."),1);
        int r=newRule(); rule[r]->addSymbol(&integers[slot][i]);
        if(i<bound) for(int j=0;j<decimals;++j) rule[r]->addSymbol(&Digit0);
        mag.addRule(rule[r]);
    }
    for(int sign=0;sign<2;++sign) {
        int r=newRule(); rule[r]->addSymbol(&Lpar);
        if(sign) rule[r]->addSymbol(&Minus);
        rule[r]->addSymbol(&mag); rule[r]->addSymbol(&Rpar); target.addRule(rule[r]);
    }
}
