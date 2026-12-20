#pragma once

#include <atomic>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

using AccountId = unsigned long long;
using Money = long long;

class BankOperationError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class Bank {
public:
    explicit Bank(Money cash);

    AccountId OpenAccount();

    Money CloseAccount(AccountId account);

    void DepositMoney(AccountId account, Money amount);

    void WithdrawMoney(AccountId account, Money amount);

    bool TryWithdrawMoney(AccountId account, Money amount);

    Money GetAccountBalance(AccountId account) const;

    Money GetCash() const;

    unsigned long long GetOperationsCount() const;

private:
    mutable std::mutex m_mutex;
    std::unordered_map<AccountId, Money> m_accounts;

    Money m_cash;
    AccountId m_nextAccountId = 1;

    mutable std::atomic<unsigned long long> m_operationsCount{0};
};