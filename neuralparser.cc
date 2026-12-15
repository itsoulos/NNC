# include <neuralparser.h>
# include <math.h>
# include <stdio.h>
# include <stdlib.h>
# include <string.h>

static double sig(double x)
{
	return 1.0/(1.0+exp(-x));
}

static double sigder(double x)
{
	double s=sig(x);
	return s*(1-s);
}


NeuralParser::NeuralParser(int Dimension)
{
	dimension = Dimension;
}

double	NeuralParser::valError()
{
	return 0.0;
}

int	NeuralParser::getDimension() const
{
	return dimension;
}

void	NeuralParser::makeVector(string str)
{
	outputWeights.clear();
    // Strip extra output coefficients before using the existing scalar parser.
    if(str.find(':')!=string::npos) {
    string scalar; size_t pos=0;
    while(pos<str.size()) {
        size_t mul=str.find("*sig(",pos); if(mul==string::npos) break;
        size_t end=str.find("))",mul); if(end==string::npos) break;
        Data a; size_t p=pos;
        while(p<mul) { size_t l=str.find('(',p), r=str.find(')',l); if(l==string::npos || r==string::npos || r>=mul) break; a.push_back(atof(str.substr(l+1,r-l-1).c_str())); p=r+1; }
        if(a.empty()) break;
        outputWeights.push_back(a);
        size_t first=str.find(')',pos);
        if(!scalar.empty()) scalar+="+";
        scalar+=str.substr(pos,first-pos+1)+str.substr(mul,end+2-mul);
        pos=end+2; if(pos<str.size() && str[pos]=='+') ++pos;
    }
    str=scalar;
    }
    node.resize(0);
	int index=0;
    while(index<(int)str.size())
	{
		//format of node
		//(out)*sig(multiplier-list+(bias))
		string s="",s1="";	
		if(index>=str.size()) break;
		while(str[index]=='(' || str[index]=='+' || str[index]==')') index++;
		if(index>=str.size()) break;
		while(str[index]!=')')
		{
			s=s+str[index];
			index++;
		}
		int nodesize=node.size();
		node.resize(nodesize+1);
		node[nodesize].out=atof(s.c_str());	
		node[nodesize].mult.resize(0);
		//take the *sig(
		index++;index++;index++;index++;index++;
		int nodeTermFlag=0;
		do
		{
			//take the ( 
			while(str[index]=='(') index++;	
			s="";
			while(str[index]!=')')
			{
				s=s+str[index];
				index++;
			}
			//if the next item is ), the we set nodeTermFlag to 1 (bias)
			//otherwise we find the x_i element
			index++;
			if(index>=str.size() || str[index]==')')
			{
				nodeTermFlag=1;
				node[nodesize].bias=atof(s.c_str());
			}
			else //it is *
			{
				//take the x
				index++;index++;
				s1="";
				while(isdigit(str[index]))
				{
					s1=s1+str[index];
					index++;
				}
				if(str[index]=='+') index++;
				int k=node[nodesize].mult.size();
				node[nodesize].mult.resize(k+1);
				node[nodesize].mult[k].m=atof(s.c_str());
				node[nodesize].mult[k].index=atoi(s1.c_str());
			}
		}while(!nodeTermFlag);
		if(index>=str.size()) break;
	}
	weight.resize(node.size()*(dimension+2));
	fixstatus.resize(weight.size());
	for(int i=0;i<weight.size();i++) fixstatus[i]=0;
	for(int i=1;i<=node.size();i++)
	{
		weight[(dimension+2)*i-(dimension+1)-1]=node[i-1].out;
		weight[(dimension+2)*i-1]=node[i-1].bias;
		for(int j=1;j<=dimension;j++)
		{
			double sum=0.0;
			for(int k=0;k<node[i-1].mult.size();k++)
			{
				if(node[i-1].mult[k].index==j) 
					sum+=node[i-1].mult[k].m;
			}
			weight[(dimension+2)*i-(dimension+1)+j-1]=sum;
			if(sum==0.0) 
			  fixstatus[(dimension+2)*i-(dimension+1)+j-1]=1;
		}
	}
    rebuildActive();
}

string	NeuralParser::print()
{
	int nodes=weight.size()/(dimension+2);
	string s="";
	for(int i=1;i<=nodes;i++)
	{
		string k="";
		for(int j=1;j<=dimension;j++)
		{
			char ss[100];
			sprintf(ss,"%.5lf",weight[(dimension+2)*i-(dimension+1)+j-1]);
			char s1[100];
			sprintf(s1,"%d",j);
			k=k+"("+ss+")"+"*x["+s1+"]";
		}
		char ss[100];
		sprintf(ss,"%.5lf",weight[(dimension+2)*i-1]);
		k=k+"+("+ss+")";
		sprintf(ss,"%.5lf",weight[(dimension+2)*i-(dimension+1)-1]);
		s=s+"("+ss+")*sig("+k+")";
		if(i!=nodes) s=s+"+";
	}
	return s;
}

void	NeuralParser::getWeights(vector<double> &w)
{
	w.resize(weight.size());
	w = weight;
}

void	NeuralParser::setWeights(vector<double> w)
{
	weight = w;
    rebuildActive();
}

void	NeuralParser::getFixStatus(vector<int> &status)
{
	status.resize(fixstatus.size());
	status = fixstatus;
}

void NeuralParser::rebuildActive() {
    active.resize(hiddenCount());
    for(int j=0;j<hiddenCount();++j) {
        active[j].clear();
        for(int k=0;k<dimension;++k)
            if(weight[j*(dimension+2)+1+k]!=0.0) active[j].push_back(k);
    }
}
double NeuralParser::eval(const vector<double> &xpoint) {
    return eval(xpoint.data());
}
double NeuralParser::eval(const double *xpoint) {
    double per=0;
    for(int j=0;j<hiddenCount();++j) {
        int b=j*(dimension+2); double arg=0;
        for(int k:active[j]) arg+=xpoint[k]*weight[b+1+k];
        arg+=weight[b+dimension+1];
        per+=weight[b]*sig(arg);
    }
    return per;
}

void	NeuralParser::getDeriv(vector<double> xpoint,vector<double> &g)
{
	int nodes=weight.size()/ (dimension + 2);
	for(int i=1;i<=nodes;i++)
	{
		double arg=0.0;
		for(int j=1;j<=dimension;j++)
		{
			int pos=(dimension+2)*i-(dimension+1)+j;
			arg+=xpoint[j-1]*weight[pos-1];
		}
		arg+=weight[(dimension+2)*i-1];
		double s=sig(arg);
		double s2=sigder(arg);
		g[(dimension+2)*i-(dimension+1)-1]=s;
		g[(dimension+2)*i-1]=weight[(dimension+2)*i-(dimension+1)-1]*s2;
		for(int j=1;j<=dimension;j++)
		{
			int pos=(dimension+2)*i-(dimension+1)+j;
			g[pos-1]=weight[(dimension+2)*i-(dimension+1)-1]*xpoint[j-1]*s2;
		}
	}
}



double  NeuralParser::evalDeriv(vector<double> xpoint,int pos)
{
	int nodes=weight.size()/ (dimension + 2);
	double per=0.0;
	for(int i=1;i<=nodes;i++)
	{
		double arg=0.0;
		for(int j=1;j<=dimension;j++)
		{
			int mypos=(dimension+2)*i-(dimension+1)+j;
			arg+=xpoint[j-1]*weight[mypos-1];
            if(fabs(weight[mypos-1])>100) return 1e+100;
		}
		arg+=weight[(dimension+2)*i-1];
		double s=sig(arg);
		per+=weight[(dimension+2)*i-(dimension+1)-1]*s*(1.0-s)*weight[(dimension+2)*i-(dimension+1)+pos-1];
	}
	return per;
}

void	NeuralParser::getXDeriv(vector<double> xpoint,int pos,vector<double> &g)
{
	int nodes=weight.size()/ (dimension + 2);
	for(int i=1;i<=nodes;i++)
	{
		double arg=0.0;
		for(int j=1;j<=dimension;j++)
		{
			int mypos=(dimension+2)*i-(dimension+1)+j;
			arg+=xpoint[j-1]*weight[mypos-1];
		}
		arg+=weight[(dimension+2)*i-1];
		double s=sig(arg);
		double w1=weight[(dimension+2)*i-(dimension+1)-1];
		double w2=weight[(dimension+2)*i-(dimension+1)+pos-1];
		double sigder=s*(1-s);
		double sigder2=s*(1-s)*(1-2.0*s);
		double sigder3=sigder*(6*s*s-6*s+1);
		g[(dimension+2)*i-1]=w1*w2*sigder2;
		g[(dimension+2)*i-(dimension+1)-1]=w2*sigder;
		for(int j=1;j<=dimension;j++)
		{
			int mypos=(dimension+2)*i-(dimension+1)+j;
			if(j!=pos)
			g[mypos-1]=w1*w2*xpoint[j-1]*sigder2;
			else
			g[mypos-1]=w1*sigder+w1*w2*xpoint[j-1]*sigder2;
		}
	}
}

double	NeuralParser::evalDeriv2(vector<double> xpoint,int pos)
{
	int nodes=weight.size()/ (dimension + 2);
	double per=0.0;
	for(int i=1;i<=nodes;i++)
	{
		double arg=0.0;
		for(int j=1;j<=dimension;j++)
		{
			int mypos=(dimension+2)*i-(dimension+1)+j;
			arg+=xpoint[j-1]*weight[mypos-1];
		}
		arg+=weight[(dimension+2)*i-1];
		double s=sig(arg);
		double w1=weight[(dimension+2)*i-(dimension+1)-1];
		double w2=weight[(dimension+2)*i-(dimension+1)+pos-1];
		per+=w1*w2*w2*s*(1.0-s)*(1.0-2*s);
	}
	return per;
}

double  NeuralParser::evalDeriv3(vector<double> xpoint,int pos)
{
    int nodes=weight.size()/ (dimension + 2);
    double per=0.0;
    for(int i=1;i<=nodes;i++)
    {
        double arg=0.0;
        for(int j=1;j<=dimension;j++)
        {
            int mypos=(dimension+2)*i-(dimension+1)+j;
            arg+=xpoint[j-1]*weight[mypos-1];
        }
        arg+=weight[(dimension+2)*i-1];
        double s=sig(arg);
        double w1=weight[(dimension+2)*i-(dimension+1)-1];
        double w2=weight[(dimension+2)*i-(dimension+1)+pos-1];
        per+=w1*w2*w2*((1-s)*(1-2*s)+2*(1-s)*(1-s));
    }
    return per;
}

void	NeuralParser::getX2Deriv(vector<double> xpoint,int pos,vector<double> &g)
{
	double v=0.0;
	double maxv=-1e+100;
	int nodes=weight.size()/ (dimension + 2);
	for(int i=1;i<=nodes;i++)
	{
		double arg=0.0;
		for(int j=1;j<=dimension;j++)
		{
			int mypos=(dimension+2)*i-(dimension+1)+j;
			arg+=xpoint[j-1]*weight[mypos-1];
		}
		arg+=weight[(dimension+2)*i-1];
		double s=sig(arg);
		double sigder=s*(1-s);
		double sigder2=s*(1-s)*(1-2.0*s);
		double sigder3=sigder*((1-2*s)*(1-2*s)-2*sigder);
		double w1=weight[(dimension+2)*i-(dimension+1)-1];
		double w2=weight[(dimension+2)*i-(dimension+1)+pos-1];
		g[(dimension+2)*i-1]=w1 * w2 * w2 * sigder3;
		g[(dimension+2)*i-(dimension+1)-1]=w2*w2*s*(1-s)*(1-2*s);
		for(int j=1;j<=dimension;j++)
		{
			int mypos=(dimension+2)*i-(dimension+1)+j;
			if(j!=pos)
			g[mypos-1]=w1*w2*w2*xpoint[j-1]*sigder3;
			else
			g[mypos-1]=2*w1*w2*sigder2+w1*w2*w2*xpoint[j-1]*sigder3;
		}
	}
}

void	NeuralParser::getX3Deriv(vector<double> xpoint,int pos,vector<double> &g)
{
    vector<double> g2=g;
    vector<double> g3=g;
    for(int i=0;i<(int)xpoint.size();i++)
    {
            double eps=pow(1e-18,1.0/3.0)*fmax(1.0,fabs(xpoint[i]));
            xpoint[i]+=eps;
            getX2Deriv(xpoint,pos,g2);
            xpoint[i]-=2.0 *eps;
            getX2Deriv(xpoint,pos,g3);
            g[i]=(g2[i]-g3[i])/(2.0 * eps);
            xpoint[i]+=eps;
    }
}

void	NeuralParser::getMargins(Data &l,Data &r)
{
	l.resize(weight.size());
	r.resize(weight.size());

	int nodes=weight.size()/ (dimension + 2);
	for(int i=1;i<=nodes;i++)
	{
		int mypos;
		for(int j=1;j<=dimension;j++)
		{
			mypos=(dimension+2)*i-(dimension+1)+j;
            l[mypos-1]=-100;
            r[mypos-1]= 100;
		}
        l[(dimension+2)*i-1]=-100;
        r[(dimension+2)*i-1]= 100;

		l[(dimension+2)*i-(dimension+1)-1]=-100;
		r[(dimension+2)*i-(dimension+1)-1]= 100;
    }

}

NeuralParser::~NeuralParser()
{
}


int NeuralParser::hiddenCount() const { return weight.size()/(dimension+2); }
void NeuralParser::preactivations(const Data &x, Data &z) const {
    z.resize(hiddenCount());
    for(int j=0;j<hiddenCount();++j) {
        int b=j*(dimension+2); double v=0;
        for(int k:active[j]) v+=x[k]*weight[b+1+k];
        z[j]=v+weight[b+dimension+1];
    }
}
bool NeuralParser::evalOutputs(const Data &x, Data &y, Data *pre) const {
    if(pre) pre->resize(hiddenCount());
    if(outputWeights.empty() || outputWeights.size()!=size_t(hiddenCount())) return false;
    y.assign(outputWeights[0].size(),0.0);
    for(int j=0;j<hiddenCount();++j) {
        if(outputWeights[j].size()!=y.size()) return false;
        int b=j*(dimension+2); double z=0;
        for(int k:active[j]) z+=x[k]*weight[b+1+k];
        z+=weight[b+dimension+1]; if(!std::isfinite(z)) return false;
        if(pre) (*pre)[j]=z;
        double h=sig(z); for(size_t k=0;k<y.size();++k) y[k]+=outputWeights[j][k]*h;
    }
    for(double v:y) if(!std::isfinite(v)) return false;
    return true;
}
double NeuralParser::weightL2() const {
    double v=0;
    for(int j=0;j<hiddenCount();++j)
        for(int k=0;k<=dimension;++k) { double w=weight[j*(dimension+2)+k]; v+=w*w; }
    for(const auto &a:outputWeights) for(size_t k=1;k<a.size();++k) v+=a[k]*a[k];
    return v;
}

double NeuralParser::outputL2() const {
    double s=0;
    for(int j=0;j<hiddenCount();++j) { double a=weight[j*(dimension+2)]; s+=a*a; }
    for(const auto &a:outputWeights) for(size_t k=1;k<a.size();++k) s+=a[k]*a[k];
    return s;
}
