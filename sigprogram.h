# ifndef __SIGPROGRAM__H
# include <cprogram.h>
# include <string>
using namespace std;

class	SigProgram :public Cprogram
{
	private:
		Symbol  Sig,SigFunction,Tanh,Abs,
			s0,sx,Out,smallNumber,Outputs,Sep;
	public:
		SigProgram(int d,int outputs=1);
};

# define __SIGPROGRAM__H
# endif
