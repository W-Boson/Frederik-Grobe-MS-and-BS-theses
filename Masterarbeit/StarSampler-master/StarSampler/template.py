import numpy as np

class Model:
    def __init__(self, **model_param):
        '''
        Reading in the model parameters, and perform necessary calculations 
        to setup calculation of the model density function DF(X,V).

        It is required that this __init__( ) function contains:
            self.sampler_input = [self.nX, self.nV, self.Xlim, self.Vlim], where
                              nX (int)   : number of spatial variables.
                              nV (int)   : number of velocity variables.
                              Xlim (list): [min, max], range of the spatial variables
                              Vlim (list): [min, max], range of the velocity variables. 
        '''

        # Perform necessary calculations to setup King model, and use for DF calculation
        
        # Beispiel für ein Plummer-Profil:
        self.r_star = model_param.get('r_star', 1.0)
        self.L      = model_param.get('L', 1.0)
        # Wir arbeiten in 1D Radius + 1D Geschwindigkeit:
        self.nX = 1
        self.nV = 1
        # Radius [0, r_max]:
        self.Xlim = [0.0, 5.0*self.r_star]
        # Geschwindigkeit [0, v_esc]:
        v_esc = np.sqrt(2 * model_param.get('phi0', 1.0))
        self.Vlim = [0.0, v_esc]
        self.sampler_input = [self.nX, self.nV, self.Xlim, self.Vlim]
        # Speichere alle Parameter für DF-Berechnung
        self.params = model_param

    def DF(self, X, V):
        '''
        SFW probability function

        @param X: list of input position coordinates (i.e. [r]).
               V: list of input velocity coordinates (i.e. [v]).

        Results from __init__() needed for the DF(X,V) calculation:  
           a) model param_list = [a,d,e, Ec, rlim, b0, b1, alp, q, Jb, rho, rs, alpha, beta, gamma] 
           b) context = [fP], where
                     fP(x): potential function of king model, where x = r/r0, 
                            where r0 is the king radius

        Return: probability of coordinates in X, V
        '''

        rho0  = self.params['rho0']
        rs    = self.params['rs']
        gamma = self.params['gamma']
        # Damit berechnest du dann p(X,V):
        r = X[0]; v = V[0]
        # z.B. Plummer-Dichte mit diesen Werten:
        rho_r = rho0 * (1 + (r/rs)**2)**(-gamma)
        sigma = self.params['sigma']
        f_v = np.exp(-0.5*(v/sigma)**2) / (np.sqrt(2*np.pi)*sigma)
        return rho_r * f_v(v)





