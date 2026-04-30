runningtime=cputime;  %record computation time

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%      MODEL & DESIGN SPACE SET UP                 %        
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% One variable: x  in [-1, 1] 
% Polynomial regression models with degrees 2,3,4   
% Compute various optimal designs 
% A-optimality criteria

N = 201; %number of points in the discrete design space S_N
dp = ndgrid(linspace(-1, 1, N)); %Equally spaced points in S_N

% Vectors for computing information matrices below
% y ~ 1 + x+ x^2 Model 1
% y ~ 1 + x+ x^2+ x^3 Model 2
% y ~ 1 + x+ x^2+ x^3 + x^4 Model 3 
all_z_vectors1 = [ones(N, 1) dp dp.^2];
all_z_vectors2 = [ones(N, 1) dp dp.^2 dp.^3];
all_z_vectors3 = [ones(N, 1) dp dp.^2 dp.^3 dp.^4];

%sizes for the information matrices
q1 = size(all_z_vectors1, 2);  
q2 = size(all_z_vectors2, 2);
q3 = size(all_z_vectors3, 2);

    A1i=zeros(q1,q1,N);  %Model 1: information matrix
    for i=1:N
    f0=all_z_vectors1(i,:);
    A1i(:,:,i)=f0'*f0;
    end

    A2i=zeros(q2,q2,N);  %Model 2: information matrix
    for i=1:N
    f0=all_z_vectors2(i,:);
    A2i(:,:,i)=f0'*f0;
    end

    A3i=zeros(q3,q3,N);  %Model 3: information matrix
    for i=1:N
    f0=all_z_vectors3(i,:);
    A3i(:,:,i)=f0'*f0;
    end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%           COMPUTING SINGLE-OBJECTIVE             %
%            A-OPTIMAL DESIGNS via CVX               %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

tol=1e-4; % Treat weights of smaller than tol as 0

%Compute A-optimal designs for the three models
%Model 1
cvx_begin
    variable A_opt_w1(N)
    expression inf1(q1, q1)
    
    for j = 1:N 
        inf1 = inf1 + A_opt_w1(j)*A1i(:,:,j);
    end
    
    minimize ( trace_inv(inf1))   

    0 <= A_opt_w1 <= 1;
    sum(A_opt_w1) == 1;
cvx_end

%Display the A-optimal design
Aopt_d1=[dp(find(A_opt_w1>tol)) ...
    A_opt_w1(find(A_opt_w1>tol))]
 
Aloss1=trace(inv(inf1));
 
%Model 2
cvx_begin     
    variable A_opt_w2(N)
    expression inf2(q2, q2)
    
    for j = 1:N 
        inf2 = inf2 + A_opt_w2(j)*A2i(:,:,j);
    end
    
    minimize ( trace_inv(inf2))   

    0 <= A_opt_w2 <= 1;
    sum(A_opt_w2) == 1;
cvx_end

%Display the A-optimal design
Aopt_d2=[dp(find(A_opt_w2>tol)) ...
    A_opt_w2(find(A_opt_w2>tol))]
 
Aloss2=trace(inv(inf2));

%Model 3
cvx_begin
    variable A_opt_w3(N)
    expression inf3(q3, q3)
    
    for j = 1:N 
        inf3 = inf3 + A_opt_w3(j)*A3i(:,:,j);
    end
    
    minimize ( trace_inv(inf3))   

    0 <= A_opt_w3 <= 1;
    sum(A_opt_w3) == 1;
cvx_end

%Display the A-optimal design
Aopt_d3=[dp(find(A_opt_w3>tol)) ...
    A_opt_w3(find(A_opt_w3>tol))]

Aloss3=trace(inv(inf3));
 
%%%%%%%%%%%Compute the efficiency values for the three models
%using A_opt_w1,A_opt_w2,A_opt_w3

Eff=zeros(3,10);
%for A_opt_w1
I1=zeros(q1,q1);
I2=zeros(q2,q2);
I3=zeros(q3,q3);

for j=1:N
    I1=I1+A_opt_w1(j)*A1i(:,:,j);
    I2=I2+A_opt_w1(j)*A2i(:,:,j);
    I3=I3+A_opt_w1(j)*A3i(:,:,j);
end;

Eff(1,1)=trace(inv(I1))/Aloss1;
%Eff(2,1)=trace(inv(I2))/Aloss2;
%Eff(3,1)=trace(inv(I3))/Aloss3;

%for A_opt_w2
I1=zeros(q1,q1);
I2=zeros(q2,q2);
I3=zeros(q3,q3);

for j=1:N
    I1=I1+A_opt_w2(j)*A1i(:,:,j);
    I2=I2+A_opt_w2(j)*A2i(:,:,j);
    I3=I3+A_opt_w2(j)*A3i(:,:,j);
end;

Eff(1,2)=trace(inv(I1))/Aloss1;
Eff(2,2)=trace(inv(I2))/Aloss2;
%Eff(3,2)=trace(inv(I3))/Aloss3;

%for A_opt_w3
I1=zeros(q1,q1);
I2=zeros(q2,q2);
I3=zeros(q3,q3);

for j=1:N
    I1=I1+A_opt_w3(j)*A1i(:,:,j);
    I2=I2+A_opt_w3(j)*A2i(:,:,j);
    I3=I3+A_opt_w3(j)*A3i(:,:,j);
end;

Eff(1,3)=trace(inv(I1))/Aloss1;
Eff(2,3)=trace(inv(I2))/Aloss2;
Eff(3,3)=trace(inv(I3))/Aloss3;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%Compute the compound optimal design
%with 1/3,1/3,1/3 combination
a1=1/3;
a2=1/3;
a3=1/3;

%MME-COM connection  (Aopt_d4 = Aopt_d7)
%a1=eta7(1); %0.5194;
%a2=eta7(2); %0.3217;
%a3=eta7(3); %0.1588;

%EFC-COM connection  (Aopt_d4 = Aopt_d9)
%a1=eta99(1); %0.5500
%a2=eta99(2); %0.2998
%a3=eta99(3); %0.1502

cvx_begin
    variable A_opt_w4(N)
    expression inf1(q1, q1)
    expression inf2(q2, q2)
    expression inf3(q3, q3)
    
    for j = 1:N 
        inf1 = inf1 + A_opt_w4(j)*A1i(:,:,j);
        inf2 = inf2 + A_opt_w4(j)*A2i(:,:,j);
        inf3 = inf3 + A_opt_w4(j)*A3i(:,:,j);
    end
    
    minimize ( a1*trace_inv(inf1)/Aloss1 + ...
        a2*trace_inv(inf2)/Aloss2+a3*trace_inv(inf3)/Aloss3 )   

    0 <= A_opt_w4 <= 1;
    sum(A_opt_w4) == 1;
cvx_end

%Display the COM-optimal design
Aopt_d4=[dp(find(A_opt_w4>tol)) ...
    A_opt_w4(find(A_opt_w4>tol))]
 
Eff(1,4) =trace_inv(inf1)/Aloss1;
Eff(2,4) =trace_inv(inf2)/Aloss2;
Eff(3,4) =trace_inv(inf3)/Aloss3;

%%%Compute the maximin optimal design
cvx_begin
    variable A_opt_w7(N)
    variable t
    expression inf1(q1, q1)
    expression inf2(q2, q2)
    expression inf3(q3, q3)
    
    for j = 1:N 
        inf1 = inf1 + A_opt_w7(j)*A1i(:,:,j);
        inf2 = inf2 + A_opt_w7(j)*A2i(:,:,j);
        inf3 = inf3 + A_opt_w7(j)*A3i(:,:,j);
    end
    
    minimize (  t )   
    trace_inv(inf1) <= t*Aloss1;
    trace_inv(inf2) <= t*Aloss2;
    trace_inv(inf3) <= t*Aloss3;
    0 <= A_opt_w7 <= 1;
    sum(A_opt_w7) == 1;
    t>=1;
cvx_end

%Display the MME-optimal design
Aopt_d7=[dp(find(A_opt_w7>tol)) ...
    A_opt_w7(find(A_opt_w7>tol))]

Eff(1,7) =trace_inv(inf1)/Aloss1;
Eff(2,7) =trace_inv(inf2)/Aloss2;
Eff(3,7) =trace_inv(inf3)/Aloss3;

   invinf1=inv(inf1);
   invinf2=inv(inf2);
   invinf3=inv(inf3);

%%%%%%%%Equivalence theorem results%%%%%%%%%
cvx_begin
    variable eta7(3)

    minimize (sum(eta7))
    
for j=1:N
    d01=trace(invinf1*A1i(:,:,j)*invinf1)/Aloss1-Eff(1,7);
    d02=trace(invinf2*A2i(:,:,j)*invinf2)/Aloss2-Eff(2,7);
    d03=trace(invinf3*A3i(:,:,j)*invinf3)/Aloss3-Eff(3,7);
    eta7(1)*d01+eta7(2)*d02+...
        eta7(3)*d03 <= tol; 
end

    eta7 >= 0;
    sum(eta7) == 1;
cvx_end

dd7=zeros(1,N);
   
for j=1:N
    d01=trace(invinf1*A1i(:,:,j)*invinf1)/Aloss1-Eff(1,7);
    d02=trace(invinf2*A2i(:,:,j)*invinf2)/Aloss2-Eff(2,7);
    d03=trace(invinf3*A3i(:,:,j)*invinf3)/Aloss3-Eff(3,7);
    dd7(1,j)=eta7(1)*d01+eta7(2)*d02+ ...
     eta7(3)*d03;
end

%%%Compute the efficiency constrained optimal design
%with e2=1.35, e3=1.35 combination 
e2=1.35;
e3=1.35;

cvx_begin
    variable A_opt_w9(N)
    expression inf1(q1, q1)
    expression inf2(q2, q2)
    expression inf3(q3, q3)
    
    for j = 1:N 
        inf1 = inf1 + A_opt_w9(j)*A1i(:,:,j);
        inf2 = inf2 + A_opt_w9(j)*A2i(:,:,j);
        inf3 = inf3 + A_opt_w9(j)*A3i(:,:,j);
    end
    
    minimize (  trace_inv(inf1) )   
     
    trace_inv(inf2) <= e2*Aloss2;
    trace_inv(inf3) <= e3*Aloss3;
    0 <= A_opt_w9 <= 1;
    sum(A_opt_w9) == 1;
cvx_end

%Display the EFC-optimal design
Aopt_d9=[dp(find(A_opt_w9>tol)) ...
    A_opt_w9(find(A_opt_w9>tol))]

Eff(1,9) =trace_inv(inf1)/Aloss1;
Eff(2,9) =trace_inv(inf2)/Aloss2;
Eff(3,9) =trace_inv(inf3)/Aloss3;

   invinf1=inv(inf1);
   invinf2=inv(inf2);
   invinf3=inv(inf3);

%%%%%%%%Equivalence theorem results%%%%%%%%%
cvx_begin 
    variable eta9(3)

    minimize (sum(eta9))
    
    eta9(1) == 1;
for j=1:N
    d01=trace(invinf1*A1i(:,:,j)*invinf1)/Aloss1-Eff(1,9);
    d02=trace(invinf2*A2i(:,:,j)*invinf2)/Aloss2-Eff(2,9);
    d03=trace(invinf3*A3i(:,:,j)*invinf3)/Aloss3-Eff(3,9);
    eta9(1)*d01+eta9(2)*d02+...
        eta9(3)*d03 <= tol; 
end

    eta9 >= 0;   
cvx_end

dd9=zeros(1,N);
   eta99=eta9/sum(eta9);
for j=1:N
    d01=trace(invinf1*A1i(:,:,j)*invinf1)/Aloss1-Eff(1,9);
    d02=trace(invinf2*A2i(:,:,j)*invinf2)/Aloss2-Eff(2,9);
    d03=trace(invinf3*A3i(:,:,j)*invinf3)/Aloss3-Eff(3,9);
    dd9(1,j)=eta99(1)*d01+eta99(2)*d02+...
    eta99(3)*d03;
end

Effresult=Eff
eta9=eta9  %Equivalence theorem result for EFC-optimal
eta99=eta99
eta7=eta7  %Equivalence theorem result for MME-optimal  
%Computation time
resulttime=cputime-runningtime  
%%%%%%%%%%%%%%%%END
