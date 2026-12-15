# ifndef __SIGPROGRAM__H
# include <cprogram.h>
# include <string>
using namespace std;

class	SigProgram :public Cprogram
{
	private:
		Symbol  Sig,SigFunction,Tanh,Abs,
			s0,sx,Out,smallNumber,Outputs,Sep,HiddenOut,BiasOut;
        Symbol magnitudes[3];
        vector<Symbol> integers[3];
        void boundedNumber(Symbol &target,int slot,int bound,int decimals);
	public:
		SigProgram(int d,int outputs=1,int hiddenBound=0,int outputBound=0,int biasBound=0,int decimals=2);
};

# define __SIGPROGRAM__H
# endif
